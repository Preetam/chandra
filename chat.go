package main

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"strconv"
	"strings"
	"time"

	"github.com/Preetam/chandra/openrouter"
)

const logContentMax = 4000

const (
	maxTranscriptMsgs      = 100
	tokenThreshold         = 200_000
	toolCompressThreshold  = 120_000
	bytesPerToken          = 4
	maxToolResultChars     = 32000
	maxToolRoundLoops      = 8
	turnTimeout            = 3 * time.Minute
	maxToolCompressIters   = 12
	defaultOpenRouterModel = "nvidia/nemotron-3-nano-30b-a3b:free"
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
// for messages at or after keepFrom; older images stay as the inbox path in the text.
func msgsToOpenRouter(msgs []Msg, imageRoot string, keepFrom int) []openrouter.Message {
	out := make([]openrouter.Message, 0, len(msgs))
	for i, m := range msgs {
		content := m.Content
		if m.Role == "user" {
			content = wrapUserMessage(m)
		}
		om := openrouter.Message{Role: m.Role, Content: content}
		if m.Role == "user" && i >= keepFrom && imageRoot != "" {
			if rel := imageRelOf(m); rel != "" {
				if url, ok := imageDataURL(imageRoot, rel); ok {
					om.Images = []openrouter.ImageInput{{URL: url}}
				}
			}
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

func wrapUserMessage(m Msg) string {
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
	b.WriteString(">")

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
	if rel != "" {
		if strings.TrimSpace(caption) != "" {
			b.WriteString("\n<caption>")
			b.WriteString(xmlEscape(caption))
			b.WriteString("</caption>")
		}
		b.WriteString("\n<attachment")
		writeAttr(&b, "path", rel)
		writeAttr(&b, "mime", m.AttachMIME)
		b.WriteString("/>")
	} else if caption != "" {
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

func buildSystemPrompt(nowTZ time.Time, thread ChatThread, always string) string {
	sys := fmt.Sprintf(`Current date and time: %s (%s)

You are Chandra, a personal assistant on Telegram. Be concise and direct.
Use a tool when it can do the task. After tools, reply with what you found or did.
Do not invent tool results. If a tool returns an error, say so.

People:
Each user message is wrapped in <message> with sender and sender_id. Use those to tell people apart. The last <message> is the one to answer.
A file is an <attachment path="inbox/..."> element. Its caption is in <caption>.

Standing instructions:
ALWAYS.md is loaded below on every turn.
read_always returns the file. write_always replaces the entire file; pass the full text you want kept.

Files:
- Files the user sends are saved under inbox/. The path is the <attachment> path attribute.
- A recent JPEG, PNG, or GIF is attached to its <message>. After a few more messages, only that text remains.
- send_file queues a file under the data directory for Telegram. path is relative. kind is document or photo.

If a tool result says confirmation is required, ask the user to reply /confirm. Do not claim the action already happened.
The user can send /cancel to stop the current task and /reset to clear this chat.`,
		nowTZ.Format("2006-01-02 15:04 MST"), timezone)

	sys += "\n\n<always>\n" + xmlEscape(always) + "\n</always>"
	if thread.Summary != "" {
		sys += "\n\n[Earlier context]\n" + thread.Summary
	}
	return sys
}

func chatWithTools(ctx context.Context, client completer, model string, thread ChatThread, env InboundEnvelope, reg *Registry, always, imageRoot string) ([]Msg, string, *PendingTool, error) {
	tools := reg.Definitions()
	nowTZ := time.Now().In(loadTimezone())
	sysContent := buildSystemPrompt(nowTZ, thread, always)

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
	for round := 0; round < maxToolRoundLoops; round++ {
		if err := ctx.Err(); err != nil {
			return turnMsgs, "", pending, err
		}
		history := make([]Msg, 0, len(thread.Msgs)+len(turnMsgs))
		history = append(history, thread.Msgs...)
		history = append(history, turnMsgs...)
		keepFrom := len(thread.Msgs) - imageAttachWindow
		if keepFrom < 0 {
			keepFrom = 0
		}
		msgs := append([]openrouter.Message{{Role: "system", Content: sysContent}},
			msgsToOpenRouter(history, imageRoot, keepFrom)...)

		resp, err := client.ChatCompletion(ctx, &openrouter.ChatCompletionRequest{
			Model:      model,
			Messages:   msgs,
			Tools:      tools,
			ToolChoice: "auto",
		})
		if err != nil {
			return turnMsgs, "", pending, err
		}

		choice := resp.Choices[0]
		if len(choice.Message.ToolCalls) == 0 {
			reply := strings.TrimSpace(choice.Message.Content)
			slog.Info("llm message",
				"role", "assistant",
				"round", round,
				"model", model,
				"content_len", len(reply),
				"finish_reason", choice.FinishReason,
			)
			turnMsgs = append(turnMsgs, Msg{Role: "assistant", Content: choice.Message.Content})
			return turnMsgs, reply, pending, nil
		}

		calls := normalizeToolCalls(choice.Message.ToolCalls)
		for i := range calls {
			if calls[i].ID == "" {
				calls[i].ID = fmt.Sprintf("call_missing_%d_%d", round, i)
			}
		}
		slog.Info("llm message",
			"role", "assistant",
			"round", round,
			"model", model,
			"tool_call_count", len(calls),
		)
		turnMsgs = append(turnMsgs, Msg{
			Role:      "assistant",
			Content:   choice.Message.Content,
			ToolCalls: calls,
		})
		stopped := false
		for _, tc := range calls {
			var out string
			var callErr error
			if err := ctx.Err(); err != nil {
				out = "Error: stopped"
				callErr = err
				stopped = true
			} else {
				out, callErr = runToolCall(ctx, reg, tc, &pending)
				if callErr != nil && ctx.Err() != nil {
					out = "Error: stopped"
					stopped = true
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
			turnMsgs = append(turnMsgs, Msg{
				Role:       "tool",
				ToolCallID: tc.ID,
				Name:       tc.Function.Name,
				Content:    out,
			})
		}
		if stopped {
			return turnMsgs, "", pending, ctx.Err()
		}
	}
	return turnMsgs, "", pending, fmt.Errorf("tool loop exceeded %d rounds", maxToolRoundLoops)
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

func ensureTelegramReply(s string) string {
	if strings.TrimSpace(s) != "" {
		return s
	}
	return "I handled that internally but didn’t produce reply text—try asking again, or I can restate what changed."
}
