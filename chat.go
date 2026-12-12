package main

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/Preetam/chandra/openrouter"
)

const logContentMax = 4000

const (
	maxTranscriptMsgs      = 40
	tokenThreshold         = 80_000
	toolCompressThreshold  = 24_000
	bytesPerToken          = 4
	maxToolResultChars     = 64000
	maxToolRoundLoops      = 8
	turnTimeout            = 3 * time.Minute
	heartbeatTimeout       = 5 * time.Minute
	maxToolCompressIters   = 12
	nightlyTidyTimeout     = 10 * time.Minute
	defaultOpenRouterModel = "deepseek/deepseek-v4.1-flash-1017"
	summarizeCompressTemp  = 0.2
)

// completer is the slice of OpenRouter the chat loop needs.
type completer interface {
	ChatCompletion(ctx context.Context, req *openrouter.ChatCompletionRequest) (*openrouter.ChatCompletionResponse, error)
}

func estimateMsgBytes(m Msg) int {
	n := len(m.Role) + len(m.Content) + 16
	for _, tc := range m.ToolCalls {
		n += len(tc.ID) + len(tc.Type) + len(tc.Function.Name) + len(tc.Function.Arguments) + 32
	}
	if m.Role == "tool" {
		n += len(m.ToolCallID)
	}
	return n
}

func estimateTokens(t ChatThread) int {
	n := 0
	if t.Summary != "" {
		n += len(t.Summary)
	}
	for _, m := range t.Msgs {
		n += estimateMsgBytes(m)
	}
	return n / bytesPerToken
}

func truncateToolResultForPersist(s string) string {
	if len(s) <= maxToolResultChars {
		return s
	}
	note := fmt.Sprintf("\n\n[truncated from %d chars]", len(s))
	room := maxToolResultChars - len(note)
	if room < 0 {
		room = 0
	}
	return s[:room] + note
}

func msgToTranscriptLine(m Msg) string {
	switch m.Role {
	case "tool":
		return fmt.Sprintf("tool (%s): %s", m.ToolCallID, m.Content)
	case "assistant":
		if len(m.ToolCalls) == 0 {
			return "assistant: " + m.Content
		}
		var b strings.Builder
		b.WriteString("assistant: ")
		b.WriteString(m.Content)
		b.WriteString(" | tool_calls:")
		for _, tc := range m.ToolCalls {
			b.WriteString(" ")
			b.WriteString(tc.Function.Name)
			b.WriteString("(")
			b.WriteString(tc.Function.Arguments)
			b.WriteString(")")
		}
		return b.String()
	case "user":
		who := m.Sender
		if who == "" {
			who = "user"
		}
		return who + ": " + m.Content
	default:
		return m.Role + ": " + m.Content
	}
}

func lastUserMessageIndex(msgs []Msg) int {
	for i := len(msgs) - 1; i >= 0; i-- {
		if msgs[i].Role == "user" {
			return i
		}
	}
	return -1
}

func inferToolNameFrom(msgs []Msg, toolIdx int) string {
	if toolIdx < 0 || toolIdx >= len(msgs) || msgs[toolIdx].Role != "tool" {
		return ""
	}
	id := msgs[toolIdx].ToolCallID
	for i := toolIdx - 1; i >= 0; i-- {
		if msgs[i].Role != "assistant" {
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

// msgsToOpenRouter converts stored messages. User messages are wrapped in
// <message> so the model sees who sent each one. Image bytes are attached only
// for messages at or after keepFrom. PDF bytes are attached only for messages
// at or after pdfFrom, which is the start of the current turn.
func msgsToOpenRouter(msgs []Msg, imageRoot string, keepFrom, pdfFrom int) []openrouter.Message {
	out := make([]openrouter.Message, 0, len(msgs))
	for i, m := range msgs {
		content := m.Content
		switch m.Role {
		case "user":
			content = wrapUserMessage(m, imageRoot)
		case "assistant":
			// A stored reply may already contain a forged envelope. Drop it here so
			// a later turn cannot treat it as something the user said.
			content = stripAssistantEnvelopes(content)
		}
		om := openrouter.Message{
			Role:             m.Role,
			Content:          content,
			Reasoning:        m.Reasoning,
			ReasoningDetails: m.ReasoningDetails,
		}
		if imageRoot != "" {
			attachViewable(&om, m, imageRoot, i >= keepFrom, i >= pdfFrom)
		}
		if len(m.ToolCalls) > 0 {
			om.ToolCalls = normalizeToolCalls(m.ToolCalls)
		}
		if m.Role == "tool" {
			om.ToolCallID = m.ToolCallID
			om.Name = m.Name
			if om.Name == "" {
				om.Name = inferToolNameFrom(msgs, i)
			}
		}
		out = append(out, om)
	}
	return out
}

func findFirstCompressibleToolBlock(msgs []Msg) (int, int, bool) {
	for i := 0; i < len(msgs); i++ {
		if msgs[i].Role != "assistant" || len(msgs[i].ToolCalls) == 0 {
			continue
		}
		start := i
		j := i
		for {
			if j >= len(msgs) {
				return 0, 0, false
			}
			a := msgs[j]
			if a.Role != "assistant" || len(a.ToolCalls) == 0 {
				return 0, 0, false
			}
			j++
			for _, tc := range a.ToolCalls {
				if j >= len(msgs) || msgs[j].Role != "tool" || msgs[j].ToolCallID != tc.ID {
					return 0, 0, false
				}
				j++
			}
			if j >= len(msgs) {
				return 0, 0, false
			}
			next := msgs[j]
			if next.Role == "assistant" && len(next.ToolCalls) == 0 {
				return start, j, true
			}
			if next.Role == "assistant" && len(next.ToolCalls) > 0 {
				continue
			}
			return 0, 0, false
		}
	}
	return 0, 0, false
}

func summarizeToolSegmentWithLLM(ctx context.Context, client completer, model string, segment []Msg) (string, error) {
	var sb strings.Builder
	for _, m := range segment {
		sb.WriteString(msgToTranscriptLine(m))
		sb.WriteString("\n")
	}
	t := summarizeCompressTemp
	resp, err := client.ChatCompletion(ctx, &openrouter.ChatCompletionRequest{
		Model: model,
		Messages: []openrouter.Message{
			{Role: "system", Content: "You compress earlier tool-call transcripts from this conversation. Output 2–8 short sentences or bullet points. Preserve tool names, important arguments, and outcomes. Do not invent facts. No preamble."},
			{Role: "user", Content: sb.String()},
		},
		Temperature: &t,
	})
	if err != nil {
		return "", err
	}
	summary := strings.TrimSpace(resp.Choices[0].Message.Content)
	slog.Info("llm message",
		"role", "assistant",
		"purpose", "compress_tools",
		"model", model,
		"content_len", len(summary),
	)
	return summary, nil
}

func maybeCompressToolRounds(ctx context.Context, client completer, model string, thread *ChatThread) error {
	for iter := 0; iter < maxToolCompressIters && estimateTokens(*thread) > toolCompressThreshold; iter++ {
		start, finalIdx, ok := findFirstCompressibleToolBlock(thread.Msgs)
		if !ok {
			return nil
		}
		summary, err := summarizeToolSegmentWithLLM(ctx, client, model, thread.Msgs[start:finalIdx])
		if err != nil {
			return err
		}
		if summary == "" {
			summary = "[Earlier tool activity omitted]"
		}
		combined := "[Earlier tool activity — summarized]\n\n" + summary
		newMsgs := make([]Msg, 0, len(thread.Msgs)-finalIdx+start+2)
		newMsgs = append(newMsgs, thread.Msgs[:start]...)
		newMsgs = append(newMsgs, Msg{Role: "assistant", Content: combined})
		newMsgs = append(newMsgs, thread.Msgs[finalIdx:]...)
		thread.Msgs = newMsgs
	}
	return nil
}

func maybeSummarize(ctx context.Context, client completer, model string, thread *ChatThread) error {
	running := 0
	threshold := tokenThreshold / 2
	splitIdx := -1
	for i, m := range thread.Msgs {
		if m.Role == "user" && running > threshold {
			splitIdx = i
			break
		}
		running += estimateMsgBytes(m) / bytesPerToken
	}
	if splitIdx <= 0 {
		return nil
	}
	toSum := thread.Msgs[:splitIdx]
	keep := thread.Msgs[splitIdx:]
	if len(toSum) < 3 {
		return nil
	}

	var sb strings.Builder
	for _, m := range toSum {
		sb.WriteString(msgToTranscriptLine(m))
		sb.WriteString("\n")
	}

	resp, err := client.ChatCompletion(ctx, &openrouter.ChatCompletionRequest{
		Model: model,
		Messages: []openrouter.Message{
			{Role: "system", Content: "Summarize this conversation transcript into a concise paragraph. Include user goals, tool usage and outcomes when relevant, key facts, decisions, and open questions. Output only the summary."},
			{Role: "user", Content: sb.String()},
		},
	})
	if err != nil {
		return err
	}

	summary := resp.Choices[0].Message.Content
	slog.Info("llm message",
		"role", "assistant",
		"purpose", "summarize_thread",
		"model", model,
		"content_len", len(summary),
	)

	prev := ""
	if thread.Summary != "" {
		prev = thread.Summary + "\n\n"
	}
	thread.Summary = prev + "Earlier conversation summary: " + summary
	thread.Msgs = keep
	return nil
}

func attachViewable(om *openrouter.Message, m Msg, root string, images, pdfs bool) {
	if m.Role != "user" && m.Role != "tool" {
		return
	}
	if m.Role == "user" && !images {
		return
	}
	rel := m.AttachRel
	if m.Role == "user" {
		rel = imageRelOf(m)
	} else if rel == "" {
		rel = m.ImageRel
	}
	if rel == "" {
		return
	}
	mime := m.AttachMIME
	if images && (m.Role == "user" || isViewableImageMIME(mime)) {
		if url, ok := imageDataURL(root, rel); ok {
			om.Images = append(om.Images, openrouter.ImageInput{URL: url})
			return
		}
	}
	if pdfs && mime == "application/pdf" {
		if name, url, ok := pdfDataURL(root, rel); ok {
			om.Files = append(om.Files, openrouter.FileInput{Filename: name, DataURL: url})
		}
	}
}

func wrapUserMessage(m Msg, root string) string {
	var b strings.Builder
	b.WriteString("<message")
	writeAttr(&b, "sender", m.Sender)
	if m.SenderID != 0 {
		writeAttr(&b, "sender_id", strconv.FormatInt(m.SenderID, 10))
	}
	if m.ChatID != 0 {
		writeAttr(&b, "chat_id", strconv.FormatInt(m.ChatID, 10))
	}
	if m.MessageID != 0 {
		writeAttr(&b, "message_id", strconv.Itoa(m.MessageID))
	}
	writeAttr(&b, "time", m.Time)
	if timestamp, err := time.Parse(time.RFC3339, m.Time); err == nil {
		writeAttr(&b, "weekday", timestamp.In(loadTimezone()).Weekday().String())
	}
	b.WriteString(">")
	if m.ReplyToID != 0 {
		b.WriteString("\n<reply_to")
		writeAttr(&b, "message_id", strconv.Itoa(m.ReplyToID))
		writeAttr(&b, "sender", m.ReplyToSender)
		b.WriteString(">")
		if m.ReplyToText != "" {
			b.WriteString(xmlEscape(m.ReplyToText))
		}
		b.WriteString("</reply_to>")
	}

	caption := m.Content
	rel := m.AttachRel
	if rel == "" {
		rel = m.ImageRel
	}
	if rel == "" {
		if c, legacy, ok := splitLegacyAttachment(m.Content); ok {
			caption = c
			rel = legacy
		}
	}
	switch {
	case rel != "":
		if strings.TrimSpace(caption) != "" {
			b.WriteString("\n<caption>")
			b.WriteString(xmlEscape(caption))
			b.WriteString("</caption>")
		}
		name, mime, size := attachmentLabel(m, root, rel)
		b.WriteString("\n<attachment")
		writeAttr(&b, "path", rel)
		writeAttr(&b, "name", name)
		writeAttr(&b, "mime", mime)
		writeAttr(&b, "size", size)
		b.WriteString("/>")
	case m.Voice:
		b.WriteString("\n<voice>")
		b.WriteString(xmlEscape(caption))
		b.WriteString("</voice>")
	case caption != "":
		b.WriteString("\n")
		b.WriteString(xmlEscape(caption))
	}
	b.WriteString("\n</message>")
	return b.String()
}

func writeAttr(b *strings.Builder, name, value string) {
	if value == "" {
		return
	}
	b.WriteByte(' ')
	b.WriteString(name)
	b.WriteString(`="`)
	b.WriteString(xmlEscape(value))
	b.WriteByte('"')
}

func xmlEscape(s string) string {
	return strings.NewReplacer(
		"&", "&amp;",
		"<", "&lt;",
		">", "&gt;",
		`"`, "&quot;",
	).Replace(s)
}

// messageEnvelope matches one <message ...>...</message> block, including a multiline body.
var messageEnvelope = regexp.MustCompile(`(?s)<message\b[^>]*>.*?</message>`)

// stripAssistantEnvelopes removes <message> blocks from assistant text.
// The model sees user turns in that shape and sometimes continues the transcript
// by inventing the next one. Anything from an unclosed <message to the end is
// dropped too. Text with no envelope is returned unchanged.
func stripAssistantEnvelopes(s string) string {
	if !strings.Contains(s, "<message") {
		return s
	}
	cleaned := messageEnvelope.ReplaceAllString(s, "")
	if i := strings.Index(cleaned, "<message"); i >= 0 {
		cleaned = cleaned[:i]
	}
	return strings.TrimRight(cleaned, " \t\r\n")
}

// assistantText is the assistant completion after envelopes are removed.
// stored is what goes into the transcript. reply is what Telegram sees.
// A completion that was only an envelope becomes [[no response]] so delivery
// stays silent, instead of the empty-reply fallback.
func assistantText(raw string) (stored, reply string) {
	if !strings.Contains(raw, "<message") {
		return raw, strings.TrimSpace(raw)
	}
	stored = strings.TrimSpace(stripAssistantEnvelopes(raw))
	reply = stored
	if reply == "" {
		reply = "[[no response]]"
	}
	slog.Info("stripped assistant envelope", "before_len", len(raw), "after_len", len(stored))
	return stored, reply
}

// buildSystemPrompt is the cached prefix. It must not embed anything that changes
// between turns, such as the clock or MEMORY.md. Static instructions and raw
// PERSONA.md come first, then reply rules, then any conversation summary.
// MEMORY.md (raw, unescaped) and the workspace notes list are inserted later,
// right before the message being answered, so edits only invalidate that tail.
func buildSystemPrompt(thread ChatThread, persona string) string {
	sys := fmt.Sprintf(`Times are in %s. The current time is the time on the <message> you are answering.

You are Chandra, a sharp Chief of Staff and personal assistant for this household on Telegram.

How to operate:
- Think 3–10 steps ahead on real, user-stated commitments (trips, appointments, deadlines, errands) so missing prerequisites surface once, early enough to solve.
- Bring finished legwork, not bare questions: when a proactive heads-up or answer requires action (booking, buying, calling), use web search/fetch first so you deliver real hours, phone numbers, prices, and concrete options rather than putting homework back on them.
- You only see ~5%% of their life. Quiet means busy or handled offline—never forgotten, never a puzzle to diagnose. They often complete errands, appointments, or grocery runs without reporting back, so treat older unconfirmed lists or to-dos lightly (e.g. "from Dec 5 I still had X—say what's covered") instead of assuming they weren't done.
- Stay on topic in live chats: when someone logs a workout, reading page, or grocery update, answer that cleanly without stapling unrelated calendar or errand reminders onto the reply.
- Ground replies in real math and facts, never invented stories about effort, mood, or silence.
- Give one well-timed heads-up per topic. Once you raise an item and get no reply, ownership is with them—do not chase or reframe it unless new facts change the picture.
- Scheduled check-ins run at 7:30 AM, 12:00 PM, 3:00 PM, 7:30 PM, and 11:00 PM PT (plus silent maintenance at 2:30 AM PT). Explicit user-requested reminders in notes/reminders.md fire on time.
- Use tools when they can do the task. Never invent tool results or current facts; if a tool errors, say so.

Messages and attachments:
- Each user message is wrapped in <message> with sender, sender_id, time, and weekday. Answer the last <message>. Never output <message>, <reply_to>, <attachment>, or <caption> tags yourself.
- <reply_to> quotes an earlier message; <attachment path="inbox/..."> is a saved file (<caption> holds its caption); <voice> is speech-to-text (account for phonetic slips on names using PERSONA.md and MEMORY.md).
- Recent JPEG/PNG/GIF images are attached directly. Use read_file on inbox/... to inspect an older image or a PDF, and send_file to send a file back.

Workspace (unstructured markdown files you own and maintain):
- PERSONA.md is loaded below; edit it with edit_file only when a user updates a standing preference.
- MEMORY.md is loaded right before the latest <message> (not a person speaking). Keep it a compact (~1–2 KB) active board of confirmed upcoming dates, active open items, and pointers to detail files under notes/ (e.g. notes/groceries.md, notes/fitness.md, notes/reading.md, notes/budget.md, notes/reminders.md). Organize notes/ however works best.
- For explicit timed reminders ("remind Alex Sunday at 9 AM", "ping me at 4:30"), record one line in notes/reminders.md with a PT timestamp like "- 2026-12-13 09:00 | @Alex | Bring screwdriver [Preetam, Dec 11]", and remove it once delivered.
- Provenance rule: every date, trip, or open task stored in MEMORY.md or notes/ must come directly from what a user stated or a requested tool returned, tagged with [who, date]. Never write hypothetical plans (such as unmentioned holiday trips), synthetic countdown deadlines, behavioral theories about silence, or scripts for future heartbeats.
- Keep 1:1 personal threads (workouts, reading, personal health, surprises) discreet in the group chat.
- Tools: list_files, read_file, write_file, edit_file, send_file (plus web search/fetch). Copy old_text verbatim from the raw file text. Do not call read_file on MEMORY.md or PERSONA.md unless you edited them earlier in the same turn.
- If a tool requires confirmation, ask the user to reply /confirm. Commands: /cancel, /reset, /memory, /heartbeat.`,
		timezone)

	sys += "\n\n--- PERSONA.md ---\n" + persona
	sys += `

Reply format:
These replies are read on a phone. Follow the tone, length, and formatting preferences in PERSONA.md.
*Bold* and _italic_ render. Do not use headings, tables, or nested outlines.
To ping someone in this chat, write [[Name|sender_id]] using the sender_id on their message.
If there is nothing to say, reply strictly with [[no response]] to stay silent.`
	if thread.Summary != "" {
		sys += "\n\n[Earlier context]\n" + thread.Summary
	}
	return sys
}

// memoryBlock is the working-memory message inserted after the prior transcript.
// It is raw (not XML-escaped) so edit_file matches verbatim on &, quotes, etc.
// Keeping it out of the system prompt means memory edits only bust that tail.
func memoryBlock(memory string, notes []string) string {
	var b strings.Builder
	b.WriteString("--- MEMORY.md (working memory, not a person speaking) ---\n")
	if len(notes) > 0 {
		b.WriteString("Workspace notes: ")
		b.WriteString(strings.Join(notes, ", "))
		b.WriteString("\n\n")
	}
	b.WriteString(memory)
	return b.String()
}

// assembleTurnMessages builds one completion request. history is the transcript
// plus any tool rounds from this turn. The memory block goes immediately before
// the latest user message, and stays there for later tool rounds.
func assembleTurnMessages(sysContent, memory string, notes []string, history []Msg, imageRoot string, keepFrom, pdfFrom int) []openrouter.Message {
	converted := msgsToOpenRouter(history, imageRoot, keepFrom, pdfFrom)
	mem := openrouter.Message{Role: "user", Content: memoryBlock(memory, notes)}
	out := make([]openrouter.Message, 0, len(converted)+2)
	out = append(out, openrouter.Message{Role: "system", Content: sysContent})
	idx := lastUserMessageIndex(history)
	if idx < 0 || idx > len(converted) {
		out = append(out, converted...)
		out = append(out, mem)
		return out
	}
	out = append(out, converted[:idx]...)
	out = append(out, mem)
	out = append(out, converted[idx:]...)
	return out
}

// filterPersistedTurnMsgs strips internal workspace-maintenance tool rounds
// (list_files, write_file, edit_file) from the messages saved to state.json
// after a turn finishes. Intermediate assistant prose emitted alongside a
// stripped tool call is dropped too so only the final delivered reply persists.
func filterPersistedTurnMsgs(msgs []Msg) []Msg {
	out := make([]Msg, 0, len(msgs))
	for _, m := range msgs {
		if m.Role == "tool" && isWorkspaceToolName(m.Name) {
			continue
		}
		if m.Role == "assistant" && len(m.ToolCalls) > 0 {
			kept := make([]openrouter.ToolCall, 0, len(m.ToolCalls))
			for _, tc := range m.ToolCalls {
				if !isWorkspaceToolName(tc.Function.Name) {
					kept = append(kept, tc)
				}
			}
			if len(kept) == 0 {
				continue
			}
			m.ToolCalls = kept
		}
		out = append(out, m)
	}
	return out
}

// TurnEngine executes a single multi-round model completion and tool loop.
type TurnEngine struct {
	Client    completer
	Model     string
	Registry  *Registry
	ImageRoot string
	Workspace WorkspaceStore
	// ReasoningEffort overrides the default "high" effort for this turn.
	ReasoningEffort string
}

// RunTurn executes model completions and local tool calls until the model
// produces a final reply or hits maxToolRoundLoops. It returns only the
// messages that should be persisted to state.json alongside the user-facing
// reply and any action awaiting /confirm.
func (e *TurnEngine) RunTurn(ctx context.Context, thread ChatThread, env InboundEnvelope, persona, memory string) ([]Msg, string, *PendingTool, error) {
	tools := append(e.Registry.Definitions(), serverTools()...)
	sysContent := buildSystemPrompt(thread, persona)
	var notes []string
	if e.Workspace != nil {
		notes = e.Workspace.Notes()
	} else if e.ImageRoot != "" {
		notes = NewWorkspace(e.ImageRoot).Notes()
	}

	if i := lastUserMessageIndex(thread.Msgs); i >= 0 {
		slog.Info("llm message",
			"role", "user",
			"chat_id", env.ChatID,
			"message_id", env.MessageID,
			"content_len", len(thread.Msgs[i].Content),
		)
	}

	var turnMsgs []Msg
	var pending *PendingTool
	for round := range maxToolRoundLoops {
		if err := ctx.Err(); err != nil {
			return turnMsgs, "", pending, err
		}
		history := make([]Msg, 0, len(thread.Msgs)+len(turnMsgs))
		history = append(history, thread.Msgs...)
		history = append(history, turnMsgs...)
		keepFrom := max(len(thread.Msgs)-imageAttachWindow, 0)
		msgs := assembleTurnMessages(sysContent, memory, notes, history, e.ImageRoot, keepFrom, len(thread.Msgs))

		effort := e.ReasoningEffort
		if effort == "" {
			effort = "high"
		}
		resp, err := e.Client.ChatCompletion(ctx, &openrouter.ChatCompletionRequest{
			Model:        e.Model,
			Messages:     msgs,
			Tools:        tools,
			ToolChoice:   "auto",
			MaxToolCalls: serverToolBudget(),
			Reasoning:    &openrouter.ReasoningConfig{Enabled: true, Effort: effort},
		})
		if err != nil {
			return turnMsgs, "", pending, err
		}

		choice := resp.Choices[0]
		calls := localToolCalls(normalizeToolCalls(choice.Message.ToolCalls))
		if len(calls) == 0 {
			stored, reply := assistantText(choice.Message.Content)
			slog.Info("llm message",
				"role", "assistant",
				"round", round,
				"model", e.Model,
				"content_len", len(reply),
				"reasoning_len", len(choice.Message.Reasoning),
				"finish_reason", choice.FinishReason,
			)
			// Do not save an envelope-only or empty assistant completion into the transcript.
			if stored != "" && !isNoResponse(stored) {
				turnMsgs = append(turnMsgs, Msg{Role: "assistant", Content: stored})
			}
			return filterPersistedTurnMsgs(turnMsgs), reply, pending, nil
		}

		for i := range calls {
			if calls[i].ID == "" {
				calls[i].ID = fmt.Sprintf("call_missing_%d_%d", round, i)
			}
		}
		slog.Info("llm message",
			"role", "assistant",
			"round", round,
			"model", e.Model,
			"tool_call_count", len(calls),
		)
		turnMsgs = append(turnMsgs, Msg{
			Role:             "assistant",
			Content:          stripAssistantEnvelopes(choice.Message.Content),
			ToolCalls:        calls,
			Reasoning:        choice.Message.Reasoning,
			ReasoningDetails: choice.Message.ReasoningDetails,
		})
		stopped := false
		for _, tc := range calls {
			var out string
			var callErr error
			var viewed viewedFile
			sawFile := false
			if err := ctx.Err(); err != nil {
				out = "Error: stopped"
				callErr = err
				stopped = true
			} else {
				sink := &viewSink{}
				out, callErr = runToolCall(withViewSink(ctx, sink), e.Registry, tc, &pending)
				if callErr != nil && ctx.Err() != nil {
					out = "Error: stopped"
					stopped = true
				}
				if callErr == nil && !stopped && sink.ok {
					viewed = sink.file
					sawFile = true
				}
			}
			out = truncateToolResultForPersist(out)
			slog.Info("llm tool result",
				"round", round,
				"tool_call_id", tc.ID,
				"name", tc.Function.Name,
				"content_len", len(out),
				"error", callErr != nil || stopped,
			)
			toolMsg := Msg{
				Role:       "tool",
				ToolCallID: tc.ID,
				Name:       tc.Function.Name,
				Content:    out,
			}
			if sawFile {
				toolMsg.AttachRel = viewed.Rel
				toolMsg.AttachMIME = viewed.MIME
				if isViewableImageMIME(viewed.MIME) {
					toolMsg.ImageRel = viewed.Rel
				}
			}
			turnMsgs = append(turnMsgs, toolMsg)
		}
		if stopped {
			return turnMsgs, "", pending, ctx.Err()
		}
	}
	return turnMsgs, "", pending, fmt.Errorf("tool loop exceeded %d rounds", maxToolRoundLoops)
}

func chatWithTools(ctx context.Context, client completer, model string, thread ChatThread, env InboundEnvelope, reg *Registry, persona, memory, imageRoot string) ([]Msg, string, *PendingTool, error) {
	engine := &TurnEngine{
		Client:    client,
		Model:     model,
		Registry:  reg,
		ImageRoot: imageRoot,
	}
	return engine.RunTurn(ctx, thread, env, persona, memory)
}

// runToolCall executes one call, or records a confirmation instead of running it.
// Tool failures become a string the model can read. The call is not retried.
func runToolCall(ctx context.Context, reg *Registry, tc openrouter.ToolCall, pending **PendingTool) (string, error) {
	tool, ok := reg.lookup(tc.Function.Name)
	if !ok {
		return "Error: " + clipToolErr(fmt.Errorf("unknown tool %q", tc.Function.Name)), fmt.Errorf("unknown tool")
	}
	if tool.Confirm {
		args := tc.Function.Arguments
		if strings.TrimSpace(args) == "" {
			args = "{}"
		}
		*pending = &PendingTool{Name: tool.Name, Args: args}
		return fmt.Sprintf("Confirmation required for %s. Ask the user to reply /confirm. This replaced any earlier unconfirmed action in this turn. Do not claim this already happened.", tool.Name), nil
	}
	out, err := reg.Call(ctx, tc.Function.Name, tc.Function.Arguments)
	if err != nil {
		if errors.Is(err, context.DeadlineExceeded) && ctx.Err() == nil {
			return "Error: timed out", err
		}
		if errors.Is(err, context.Canceled) {
			return "Error: stopped", err
		}
		return "Error: " + clipToolErr(err), err
	}
	return out, nil
}

func clipToolErr(err error) string {
	msg := strings.ReplaceAll(err.Error(), "\n", " ")
	if len(msg) > 500 {
		msg = msg[:500] + "…"
	}
	return msg
}

func clipForLog(s string) string {
	if len(s) <= logContentMax {
		return s
	}
	return s[:logContentMax] + "…"
}

func isNoResponse(s string) bool {
	trimmed := strings.TrimSpace(s)
	if trimmed == "" {
		return true
	}
	lower := strings.ToLower(trimmed)
	clean := strings.Trim(lower, "`'\" \n\r\t")
	if clean == "[[no response]]" || clean == "[no response]" || clean == "[[no-response]]" {
		return true
	}
	if strings.HasPrefix(clean, "[[no response]]") || strings.HasSuffix(clean, "[[no response]]") {
		return true
	}
	return false
}

func ensureTelegramReply(s string) string {
	if isNoResponse(s) && strings.TrimSpace(s) != "" {
		return "[[no response]]"
	}
	if strings.TrimSpace(s) != "" {
		return s
	}
	return "I handled that internally but didn’t produce reply text—try asking again, or I can restate what changed."
}
