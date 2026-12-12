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
type Engine struct {
	Client    Completer
	Model     string
	Registry  *Registry
	Workspace workspace.Store
	// ReasoningEffort overrides the default "max" effort for this turn.
	ReasoningEffort string
	// MaxRounds overrides MaxToolRoundLoops when positive (e.g. for consolidation).
	MaxRounds int
	// ReadOnlyTools omits write_file and edit_file from tool definitions
	// (used for daytime heartbeats so they cannot attempt routine edits).
	ReadOnlyTools bool
}

// RunTurn executes model completions and local tool calls until the model
// produces a final reply or hits the configured round limit.
func (e *Engine) RunTurn(ctx context.Context, thread Thread, env InboundEnvelope, persona, memory string) (TurnOutcome, error) {
	tools := append(e.toolDefinitions(), ServerTools()...)
	sysPrompt := BuildSystemPrompt(thread, persona)
	notes := e.workspaceNotes()
	logInboundUser(thread.Msgs, env)

	maxRounds := e.MaxRounds
	if maxRounds <= 0 {
		maxRounds = MaxToolRoundLoops
	}
	var outcome TurnOutcome
	var turnMsgs []Message

	for round := range maxRounds {
		if err := ctx.Err(); err != nil {
			outcome.Persisted = turnMsgs
			return outcome, err
		}
		req := e.buildRequest(sysPrompt, memory, notes, thread.Msgs, turnMsgs, tools)
		resp, err := e.Client.ChatCompletion(ctx, req)
		if err != nil {
			outcome.Persisted = turnMsgs
			return outcome, err
		}

		choice := resp.Choices[0]
		calls := LocalToolCalls(normalizeToolCalls(choice.Message.ToolCalls))
		if len(calls) == 0 {
			return e.finishTurn(choice, round, turnMsgs, outcome), nil
		}
		roundMsgs, stopped := e.executeToolRound(ctx, round, choice.Message, calls, &outcome)
		turnMsgs = append(turnMsgs, roundMsgs...)
		if stopped {
			outcome.Persisted = turnMsgs
			return outcome, ctx.Err()
		}
	}
	outcome.Persisted = turnMsgs
	return outcome, fmt.Errorf("tool loop exceeded %d rounds", maxRounds)
}

func (e *Engine) workspaceNotes() []string {
	if e.Workspace == nil {
		return nil
	}
	return e.Workspace.Notes()
}

func (e *Engine) toolDefinitions() []openrouter.Tool {
	defs := e.Registry.Definitions()
	if !e.ReadOnlyTools {
		return defs
	}
	filtered := make([]openrouter.Tool, 0, len(defs))
	for _, d := range defs {
		if d.Function != nil && (d.Function.Name == ToolWriteFile || d.Function.Name == ToolEditFile) {
			continue
		}
		filtered = append(filtered, d)
	}
	return filtered
}

func (e *Engine) buildRequest(sysPrompt, memory string, notes []string, prior, turnMsgs []Message, tools []openrouter.Tool) *openrouter.ChatCompletionRequest {
	history := make([]Message, 0, len(prior)+len(turnMsgs))
	history = append(history, prior...)
	history = append(history, turnMsgs...)
	keepFrom := max(len(prior)-imageAttachWindow, 0)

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
	}
}

func (e *Engine) finishTurn(choice openrouter.Choice, round int, turnMsgs []Message, outcome TurnOutcome) TurnOutcome {
	stored, reply := cleanAssistantReply(choice.Message.Content)
	slog.Info("llm message",
		"role", "assistant",
		"round", round,
		"model", e.Model,
		"content_len", len(reply),
		"reasoning_len", len(choice.Message.Reasoning),
		"finish_reason", choice.FinishReason,
	)
	if stored != "" && !IsNoResponse(stored) {
		turnMsgs = append(turnMsgs, Message{Role: RoleAssistant, Content: stored})
	}
	outcome.Persisted = FilterPersistedTurnMsgs(turnMsgs)
	outcome.Reply = reply
	return outcome
}

func (e *Engine) executeToolRound(ctx context.Context, round int, msg openrouter.Message, calls []openrouter.ToolCall, outcome *TurnOutcome) ([]Message, bool) {
	assignMissingCallIDs(calls, round)
	slog.Info("llm message", "role", RoleAssistant, "round", round, "model", e.Model, "tool_call_count", len(calls))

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

func (e *Engine) runOneTool(ctx context.Context, round int, tc openrouter.ToolCall, outcome *TurnOutcome) (Message, bool) {
	if ctx.Err() != nil {
		return toolResultMsg(tc, "Error: stopped", nil), true
	}
	res, err := runToolCall(ctx, e.Registry, tc, &outcome.Pending)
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

func runToolCall(ctx context.Context, reg *Registry, tc openrouter.ToolCall, pending **PendingTool) (ToolResult, error) {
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
// system prefix, prior transcript, working memory block immediately before the
// latest user message, and any tool rounds appended after it.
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

// FilterPersistedTurnMsgs strips internal workspace tool rounds (list_files,
// write_file, edit_file, and text-only read_file results) and any intermediate
// prose attached to them so stale file dumps never linger in state.json.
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
		if IsWorkspaceTool(m.Name) || (m.Name == ToolReadFile && m.AttachRel == "" && m.ImageRel == "") {
			ids[m.ToolCallID] = true
		}
	}
	return ids
}

func filterKeptCalls(calls []openrouter.ToolCall, dropped map[string]bool) []openrouter.ToolCall {
	kept := make([]openrouter.ToolCall, 0, len(calls))
	for _, tc := range calls {
		if !dropped[tc.ID] && !IsWorkspaceTool(tc.Function.Name) {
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
