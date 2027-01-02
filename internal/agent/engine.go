package agent

import (
	"context"
	"fmt"
	"log/slog"
	"strings"

	"github.com/Preetam/chandra/internal/workspace"
	"github.com/Preetam/chandra/openrouter"
)

// Engine runs the multi-round completion and tool-execution loop for one turn.
//
// Prompt prefix caching invariant: every request built by Engine keeps the
// leading tokens (tool definitions + system prompt + prior transcript) byte-
// identical across turns. Neither the wall clock nor MEMORY.md appears in the
// system prompt; MEMORY.md is spliced immediately before the last user message,
// photos attach only for the arriving batch (BatchSize), and ReadOnlyTools
// rejects writes at execution time instead of altering the tool schema array.
type Engine struct {
	Client    Completer
	Model     string
	Registry  *Registry
	Workspace workspace.Store
	// Provider pins OpenRouter provider routing for sticky prefix caching.
	Provider *openrouter.ProviderConfig
	// ReasoningEffort overrides the default "max" effort for this turn.
	ReasoningEffort string
	// BatchSize is the number of newly arrived user messages at the tail of
	// thread.Msgs so all photos in a coalesced album attach on this turn only.
	BatchSize int
	// ReadOnlyTools rejects write_file and edit_file at execution time while
	// keeping the request's tool definitions identical for prefix caching.
	ReadOnlyTools bool
	// HasGroup says a shared group chat is configured. Then a 1:1 chat can read
	// the shared files but change only its own private ones and PERSONA.md.
	HasGroup bool
	// Progress, when set, receives the model's reasoning and sources as they
	// are generated. It only observes: the turn's result is the same without it.
	Progress func(openrouter.StreamEvent)
}

// RunTurn executes model completions and local tool calls until the model
// produces a final reply or hits the configured round limit.
func (e *Engine) RunTurn(ctx context.Context, thread Thread, env InboundEnvelope, persona, memory string) (TurnOutcome, error) {
	tools := append(e.Registry.Definitions(), ServerTools()...)
	sysPrompt := BuildSystemPrompt(thread, persona)
	notes := e.workspaceNotes(env.ChatID)
	memory += e.privateMemory(env.ChatID)
	ctx = WithAccess(ctx, workspace.Access{ChatID: env.ChatID, SharedReadOnly: e.HasGroup})
	logInboundUser(thread.Msgs, env)

	var outcome TurnOutcome
	var turnMsgs []Message

	for round := range MaxToolRounds {
		if err := ctx.Err(); err != nil {
			outcome.Persisted = turnMsgs
			return outcome, err
		}
		req := e.buildRequest(sysPrompt, memory, notes, thread.Msgs, turnMsgs, tools)
		resp, err := e.complete(ctx, req)
		if err != nil {
			outcome.Persisted = turnMsgs
			return outcome, err
		}

		choice := resp.Choices[0]
		calls := LocalToolCalls(normalizeToolCalls(choice.Message.ToolCalls))
		if len(calls) == 0 {
			return e.finishTurn(resp, choice, round, turnMsgs, outcome), nil
		}
		roundMsgs, stopped := e.executeToolRound(ctx, round, resp, choice.Message, calls, &outcome)
		turnMsgs = append(turnMsgs, roundMsgs...)
		if stopped {
			outcome.Persisted = turnMsgs
			return outcome, ctx.Err()
		}
	}
	outcome.Persisted = turnMsgs
	return outcome, fmt.Errorf("tool loop exceeded %d rounds", MaxToolRounds)
}

// complete runs one model call. With Progress set it streams, so the caller
// can watch; a failed stream is retried as an ordinary call, which keeps the
// rate-limit retries and means watching can never cost the turn its answer.
func (e *Engine) complete(ctx context.Context, req *openrouter.ChatCompletionRequest) (*openrouter.ChatCompletionResponse, error) {
	if streamer, ok := e.Client.(StreamingCompleter); ok && e.Progress != nil {
		resp, err := streamer.ChatCompletionStream(ctx, req, e.Progress)
		if err == nil || ctx.Err() != nil {
			return resp, err
		}

		slog.Warn("stream failed; retrying without streaming", "err", err.Error())
	}

	return e.Client.ChatCompletion(ctx, req)
}

func (e *Engine) workspaceNotes(chatID int64) []string {
	if e.Workspace == nil {
		return nil
	}
	return e.Workspace.Notes(chatID)
}

// privateMemory returns a private chat's own MEMORY.md as a block to follow the
// shared one. A group chat has none, so private text never reaches its prompt.
func (e *Engine) privateMemory(chatID int64) string {
	dir := workspace.PrivateDir(chatID)
	if e.Workspace == nil || dir == "" {
		return ""
	}

	text := e.Workspace.Load(dir + "/MEMORY.md")
	if text == "" {
		return ""
	}

	return "\n\n--- " + dir + "/MEMORY.md (only this chat sees it) ---\n" + text
}

func (e *Engine) buildRequest(sysPrompt, memory string, notes []string, prior, turnMsgs []Message, tools []openrouter.Tool) *openrouter.ChatCompletionRequest {
	history := make([]Message, 0, len(prior)+len(turnMsgs))
	history = append(history, prior...)
	history = append(history, turnMsgs...)
	window := max(e.BatchSize, imageAttachWindow)
	keepFrom := max(len(prior)-window, 0)

	effort := e.ReasoningEffort
	if effort == "" {
		effort = EffortMax
	}
	return &openrouter.ChatCompletionRequest{
		Model:        e.Model,
		Messages:     AssembleTurnMessages(sysPrompt, memory, notes, history, e.Workspace, keepFrom, len(prior)),
		Tools:        tools,
		ToolChoice:   "auto",
		MaxToolCalls: serverToolBudget(),
		Reasoning:    &openrouter.ReasoningConfig{Enabled: true, Effort: effort},
		Provider:     e.Provider,
	}
}

func (e *Engine) finishTurn(resp *openrouter.ChatCompletionResponse, choice openrouter.Choice, round int, turnMsgs []Message, outcome TurnOutcome) TurnOutcome {
	stored, reply := cleanAssistantReply(choice.Message.Content)
	e.logCompletion("stop", round, resp, choice.Message, len(reply), choice.FinishReason)
	if stored != "" && !IsNoResponse(stored) {
		turnMsgs = append(turnMsgs, Message{Role: RoleAssistant, Content: stored})
	}
	outcome.Persisted = FilterPersistedTurnMsgs(turnMsgs)
	outcome.Reply = reply
	return outcome
}

func (e *Engine) executeToolRound(ctx context.Context, round int, resp *openrouter.ChatCompletionResponse, msg openrouter.Message, calls []openrouter.ToolCall, outcome *TurnOutcome) ([]Message, bool) {
	assignMissingCallIDs(calls, round)
	e.logCompletion("tool_calls", round, resp, msg, 0, "tool_calls")

	out := make([]Message, 0, 1+len(calls))
	out = append(out, Message{
		Role:             RoleAssistant,
		Content:          StripAssistantEnvelopes(msg.Content),
		ToolCalls:        calls,
		Reasoning:        msg.Reasoning,
		ReasoningDetails: msg.ReasoningDetails,
	})

	stopped := false
	for _, tc := range calls {
		toolMsg, canceled := e.runOneTool(ctx, round, tc, outcome)
		out = append(out, toolMsg)
		if canceled {
			stopped = true
		}
	}
	return out, stopped
}

func (e *Engine) logCompletion(kind string, round int, resp *openrouter.ChatCompletionResponse, msg openrouter.Message, contentLen int, finish string) {
	attrs := []any{
		"role", RoleAssistant,
		"kind", kind,
		"round", round,
		"model", e.Model,
		"content_len", contentLen,
		"reasoning_len", len(msg.Reasoning),
		"tool_call_count", len(msg.ToolCalls),
		"finish_reason", finish,
	}
	if resp != nil {
		if resp.Provider != "" {
			attrs = append(attrs, "provider", resp.Provider)
		}
		if resp.Usage != nil {
			attrs = append(attrs,
				"prompt_tokens", resp.Usage.PromptTokens,
				"cached_tokens", resp.Usage.PromptTokensDetails.CachedTokens,
				"reasoning_tokens", resp.Usage.CompletionTokensDetails.ReasoningTokens,
				"cost", resp.Usage.Cost,
			)
		}
	}
	slog.Info("llm message", attrs...)
}

func (e *Engine) runOneTool(ctx context.Context, round int, tc openrouter.ToolCall, outcome *TurnOutcome) (Message, bool) {
	if ctx.Err() != nil {
		return toolResultMsg(tc, "Error: stopped", nil), true
	}
	res, err := runToolCall(ctx, e.Registry, tc, e.ReadOnlyTools, &outcome.Pending)
	canceled := err != nil && ctx.Err() != nil
	if canceled {
		res = ToolResult{Text: "Error: stopped"}
	}
	if err == nil && !canceled {
		appendOutbound(&outcome.Outbound, res.Outbound)
	}
	slog.Info("llm tool result",
		"round", round,
		"tool_call_id", tc.ID,
		"name", tc.Function.Name,
		"content_len", len(res.Text),
		"error", err != nil,
	)
	return toolResultMsg(tc, TruncateToolResult(res.Text), res.Viewed), canceled
}

func toolResultMsg(tc openrouter.ToolCall, content string, viewed *workspace.ViewedMedia) Message {
	m := Message{
		Role:       RoleTool,
		ToolCallID: tc.ID,
		Name:       tc.Function.Name,
		Content:    content,
	}
	if viewed != nil {
		m.AttachRel = viewed.Rel
		m.AttachMIME = viewed.MIME
		if workspace.IsViewableImageMIME(viewed.MIME) {
			m.ImageRel = viewed.Rel
		}
	}
	return m
}

func appendOutbound(dst *[]OutboundFile, added []OutboundFile) {
	for _, f := range added {
		if len(*dst) >= MaxOutboundFiles {
			return
		}
		*dst = append(*dst, f)
	}
}

func runToolCall(ctx context.Context, reg *Registry, tc openrouter.ToolCall, readOnly bool, pending **PendingTool) (ToolResult, error) {
	if readOnly && IsWorkspaceWriteTool(tc.Function.Name) {
		err := fmt.Errorf("%s is disabled during read-only heartbeats", tc.Function.Name)
		return ToolResult{Text: "Error: " + err.Error()}, err
	}
	tool, ok := reg.Lookup(tc.Function.Name)
	if !ok {
		return ToolResult{Text: "Error: " + ClipToolErr(fmt.Errorf("unknown tool %q", tc.Function.Name))}, fmt.Errorf("unknown tool")
	}
	if tool.Confirm {
		args := strings.TrimSpace(tc.Function.Arguments)
		if args == "" {
			args = "{}"
		}
		*pending = &PendingTool{Name: tool.Name, Args: args}
		return ToolResult{
			Text: fmt.Sprintf("Confirmation required for %s. Ask the user to reply /confirm. This replaced any earlier unconfirmed action in this turn. Do not claim this already happened.", tool.Name),
		}, nil
	}
	res, err := reg.Call(ctx, tc.Function.Name, tc.Function.Arguments)
	if err != nil {
		return ToolResult{Text: "Error: " + ClipToolErr(err)}, err
	}
	return res, nil
}

// ClipToolErr trims an error string on a valid UTF-8 boundary for model-visible tool output.
func ClipToolErr(err error) string {
	s := err.Error()
	if len(s) > 400 {
		return truncateUTF8(s, 400) + "…"
	}
	return s
}

// AssembleTurnMessages builds the OpenRouter message list for one completion:
//
//	[system prompt (static + PERSONA.md)]
//	[prior transcript up to the last user message]
//	[working memory (raw MEMORY.md + Workspace notes list)]
//	[last user message + any tool rounds appended in this turn]
//
// Placing MEMORY.md right before the last user message keeps the entire prior
// prefix cacheable even after MEMORY.md is edited. keepFrom limits base64
// image attachment to the arriving turn (so older user messages never mutate
// in the cached prefix), while pdfFrom limits PDF attachment to tool results
// generated during the current turn.
func AssembleTurnMessages(sysContent, memory string, notes []string, history []Message, ws workspace.Store, keepFrom, pdfFrom int) []openrouter.Message {
	converted := msgsToOpenRouter(history, ws, keepFrom, pdfFrom)
	mem := openrouter.Message{Role: RoleUser, Content: BuildMemoryBlock(memory, notes)}
	out := make([]openrouter.Message, 0, len(converted)+2)
	out = append(out, openrouter.Message{Role: RoleSystem, Content: sysContent})
	idx := lastUserMessageIndex(history)
	if idx < 0 || idx > len(converted) {
		return append(append(out, converted...), mem)
	}
	out = append(out, converted[:idx]...)
	out = append(out, mem)
	out = append(out, converted[idx:]...)
	return out
}

func msgsToOpenRouter(msgs []Message, ws workspace.Store, keepFrom, pdfFrom int) []openrouter.Message {
	out := make([]openrouter.Message, 0, len(msgs))
	for i, m := range msgs {
		om := toOpenRouterMessage(msgs, i, m, ws)
		if ws != nil {
			attachMedia(&om, m, ws, i >= keepFrom, i >= pdfFrom)
		}
		out = append(out, om)
	}
	return out
}

func toOpenRouterMessage(msgs []Message, idx int, m Message, ws workspace.Store) openrouter.Message {
	content := m.Content
	switch m.Role {
	case RoleUser:
		content = WrapUserMessage(m, ws)
	case RoleAssistant:
		content = StripAssistantEnvelopes(content)
	}
	om := openrouter.Message{
		Role:             m.Role,
		Content:          content,
		Reasoning:        m.Reasoning,
		ReasoningDetails: m.ReasoningDetails,
		ToolCalls:        normalizeToolCalls(m.ToolCalls),
	}
	if m.Role == RoleTool {
		om.ToolCallID = m.ToolCallID
		om.Name = m.Name
		if om.Name == "" {
			om.Name = inferToolName(msgs, idx)
		}
	}
	return om
}

func attachMedia(om *openrouter.Message, m Message, ws workspace.Store, allowImages, allowPDFs bool) {
	rel := mediaRelOf(m, allowImages)
	if rel == "" {
		return
	}
	media, ok := ws.DataURL(rel)
	if !ok {
		return
	}
	if media.IsImage && allowImages {
		om.Images = append(om.Images, openrouter.ImageInput{URL: media.URL})
		return
	}
	if !media.IsImage && allowPDFs && m.AttachMIME == "application/pdf" {
		om.Files = append(om.Files, openrouter.FileInput{Filename: media.Filename, DataURL: media.URL})
	}
}

func mediaRelOf(m Message, allowImages bool) string {
	switch m.Role {
	case RoleUser:
		if !allowImages {
			return ""
		}
		_, rel := resolveUserAttachment(m)
		return rel
	case RoleTool:
		if m.AttachRel != "" {
			return m.AttachRel
		}
		return m.ImageRel
	default:
		return ""
	}
}

// FilterPersistedTurnMsgs strips bulky inspection tool rounds (list_files and
// text-only read_file dumps) from state.json while keeping edit_file/write_file
// calls so future turns know an edit actually ran (avoiding paranoid re-reads).
// Draft assistant prose emitted on intermediate tool-call rounds is cleared so
// only the final delivered reply's text persists. Reasoning is cleared too: the
// model needs it only between tool rounds of the same turn, and it is never
// written to state.json, so keeping it would make the in-memory transcript
// larger than the saved one and resend every past thought on every request.
func FilterPersistedTurnMsgs(msgs []Message) []Message {
	droppedIDs := strippedToolCallIDs(msgs)
	out := make([]Message, 0, len(msgs))
	for _, m := range msgs {
		if m.Role == RoleTool && droppedIDs[m.ToolCallID] {
			continue
		}
		if m.Role == RoleAssistant && len(m.ToolCalls) > 0 {
			kept := filterKeptCalls(m.ToolCalls, droppedIDs)
			if len(kept) == 0 {
				continue
			}
			m.Content = ""
			m.Reasoning, m.ReasoningDetails = "", nil
			m.ToolCalls = kept
		}
		out = append(out, m)
	}
	return out
}

func strippedToolCallIDs(msgs []Message) map[string]bool {
	ids := map[string]bool{}
	for _, m := range msgs {
		if m.Role != RoleTool {
			continue
		}
		if IsStrippedWorkspaceTool(m.Name) || (m.Name == ToolReadFile && m.AttachRel == "" && m.ImageRel == "") {
			ids[m.ToolCallID] = true
		}
	}
	return ids
}

func filterKeptCalls(calls []openrouter.ToolCall, dropped map[string]bool) []openrouter.ToolCall {
	kept := make([]openrouter.ToolCall, 0, len(calls))
	for _, tc := range calls {
		if !dropped[tc.ID] && !IsStrippedWorkspaceTool(tc.Function.Name) {
			kept = append(kept, tc)
		}
	}
	return kept
}

func cleanAssistantReply(raw string) (stored, reply string) {
	if !strings.Contains(raw, "<message") {
		return raw, raw
	}
	stored = StripAssistantEnvelopes(raw)
	reply = stored
	if reply == "" {
		reply = "[[no response]]"
	}
	slog.Info("stripped assistant envelope", "before_len", len(raw), "after_len", len(stored))
	return stored, reply
}

func assignMissingCallIDs(calls []openrouter.ToolCall, round int) {
	for i := range calls {
		if calls[i].ID == "" {
			calls[i].ID = fmt.Sprintf("call_missing_%d_%d", round, i)
		}
	}
}

func normalizeToolCalls(tcs []openrouter.ToolCall) []openrouter.ToolCall {
	if len(tcs) == 0 {
		return nil
	}
	out := make([]openrouter.ToolCall, len(tcs))
	copy(out, tcs)
	for i := range out {
		if out[i].Type == "" {
			out[i].Type = "function"
		}
	}
	return out
}

func inferToolName(msgs []Message, toolIdx int) string {
	id := msgs[toolIdx].ToolCallID
	for i := toolIdx - 1; i >= 0; i-- {
		if msgs[i].Role != RoleAssistant {
			continue
		}
		for _, tc := range msgs[i].ToolCalls {
			if tc.ID == id {
				return tc.Function.Name
			}
		}
	}
	return ""
}

func lastUserMessageIndex(msgs []Message) int {
	for i := len(msgs) - 1; i >= 0; i-- {
		if msgs[i].Role == RoleUser {
			return i
		}
	}
	return -1
}

func logInboundUser(msgs []Message, env InboundEnvelope) {
	if i := lastUserMessageIndex(msgs); i >= 0 {
		slog.Info("llm message",
			"role", "user",
			"chat_id", env.ChatID,
			"message_id", env.MessageID,
			"content_len", len(msgs[i].Content),
		)
	}
}
