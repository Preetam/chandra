package agent

import (
	"context"
	"fmt"
	"log/slog"
	"strings"

	"github.com/Preetam/chandra/openrouter"
)

// EstimateTokens approximates the token count of thread for compaction checks.
func EstimateTokens(t Thread) int {
	n := len(t.Summary)
	for _, m := range t.Msgs {
		n += estimateMsgBytes(m)
	}
	return n / bytesPerToken
}

func estimateMsgBytes(m Message) int {
	n := len(m.Role) + len(m.Content) + 16
	for _, tc := range m.ToolCalls {
		n += len(tc.ID) + len(tc.Type) + len(tc.Function.Name) + len(tc.Function.Arguments) + 32
	}
	if m.Role == "tool" {
		n += len(m.ToolCallID)
	}
	return n
}

// TruncateToolResult bounds a tool output before persisting it to state.json.
func TruncateToolResult(s string) string {
	if len(s) <= MaxToolResultChars {
		return s
	}
	note := fmt.Sprintf("\n\n[truncated from %d chars]", len(s))
	room := max(MaxToolResultChars-len(note), 0)
	return s[:room] + note
}

// MsgToTranscriptLine renders one Message as a compact single-line summary for
// thread summarization and the nightly maintenance digest.
func MsgToTranscriptLine(m Message) string {
	switch m.Role {
	case "tool":
		return fmt.Sprintf("tool (%s): %s", m.ToolCallID, m.Content)
	case "assistant":
		return formatAssistantLine(m)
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

func formatAssistantLine(m Message) string {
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
}

// CompressToolRounds summarizes earlier completed tool-call blocks when thread
// grows beyond ToolCompressThreshold.
func CompressToolRounds(ctx context.Context, client Completer, model string, thread *Thread) error {
	for range maxToolCompressIters {
		if EstimateTokens(*thread) <= ToolCompressThreshold {
			return nil
		}
		start, finalIdx, ok := findCompressibleToolBlock(thread.Msgs)
		if !ok {
			return nil
		}
		summary, err := summarizeSegment(ctx, client, model,
			"You compress earlier tool-call transcripts from this conversation. Output 2–8 short sentences or bullet points. Preserve tool names, important arguments, and outcomes. Do not invent facts. No preamble.",
			thread.Msgs[start:finalIdx], true)
		if err != nil {
			return err
		}
		if summary == "" {
			summary = "[Earlier tool activity omitted]"
		}
		replaceToolBlock(thread, start, finalIdx, "[Earlier tool activity — summarized]\n\n"+summary)
	}
	return nil
}

func replaceToolBlock(thread *Thread, start, finalIdx int, summary string) {
	next := make([]Message, 0, len(thread.Msgs)-finalIdx+start+2)
	next = append(next, thread.Msgs[:start]...)
	next = append(next, Message{Role: "assistant", Content: summary})
	next = append(next, thread.Msgs[finalIdx:]...)
	thread.Msgs = next
}

// SummarizeThread folds the older half of thread.Msgs into thread.Summary when
// EstimateTokens exceeds TokenThreshold.
func SummarizeThread(ctx context.Context, client Completer, model string, thread *Thread) error {
	splitIdx := findSummarySplit(thread.Msgs, TokenThreshold/2)
	if splitIdx < 3 {
		return nil
	}
	summary, err := summarizeSegment(ctx, client, model,
		"Summarize this conversation transcript into a concise paragraph. Include user goals, tool usage and outcomes when relevant, key facts, decisions, and open questions. Output only the summary.",
		thread.Msgs[:splitIdx], false)
	if err != nil {
		return err
	}
	if thread.Summary != "" {
		thread.Summary += "\n\n"
	}
	thread.Summary += "Earlier conversation summary: " + summary
	thread.Msgs = thread.Msgs[splitIdx:]
	return nil
}

func findSummarySplit(msgs []Message, targetTokens int) int {
	running := 0
	for i, m := range msgs {
		if m.Role == "user" && running > targetTokens {
			return i
		}
		running += estimateMsgBytes(m) / bytesPerToken
	}
	return -1
}

func summarizeSegment(ctx context.Context, client Completer, model, instruction string, segment []Message, lowTemp bool) (string, error) {
	var sb strings.Builder
	for _, m := range segment {
		sb.WriteString(MsgToTranscriptLine(m))
		sb.WriteByte('\n')
	}
	req := &openrouter.ChatCompletionRequest{
		Model: model,
		Messages: []openrouter.Message{
			{Role: "system", Content: instruction},
			{Role: "user", Content: sb.String()},
		},
	}
	if lowTemp {
		t := summarizeCompressTemp
		req.Temperature = &t
	}
	resp, err := client.ChatCompletion(ctx, req)
	if err != nil {
		return "", err
	}
	summary := strings.TrimSpace(resp.Choices[0].Message.Content)
	slog.Info("llm message", "role", "assistant", "purpose", "summarize", "model", model, "content_len", len(summary))
	return summary, nil
}

func findCompressibleToolBlock(msgs []Message) (int, int, bool) {
	for i := range msgs {
		if end, ok := matchToolBlock(msgs, i); ok {
			return i, end, true
		}
	}
	return 0, 0, false
}

func matchToolBlock(msgs []Message, start int) (int, bool) {
	j := start
	for j < len(msgs) {
		a := msgs[j]
		if a.Role != "assistant" || len(a.ToolCalls) == 0 {
			return 0, false
		}
		var ok bool
		j, ok = advanceToolResults(msgs, j+1, a.ToolCalls)
		if !ok || j >= len(msgs) {
			return 0, false
		}
		next := msgs[j]
		if next.Role != "assistant" {
			return 0, false
		}
		if len(next.ToolCalls) == 0 {
			return j, true
		}
	}
	return 0, false
}

func advanceToolResults(msgs []Message, idx int, calls []openrouter.ToolCall) (int, bool) {
	for _, tc := range calls {
		if idx >= len(msgs) || msgs[idx].Role != "tool" || msgs[idx].ToolCallID != tc.ID {
			return 0, false
		}
		idx++
	}
	return idx, true
}
