package agent

import (
	"context"
	"fmt"
	"log/slog"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/Preetam/chandra/openrouter"
)

// EstimateTokens approximates the token count of thread using a conservative
// 4-bytes-per-token heuristic. Exact tokenization varies across models and is
// unnecessary here because compaction leaves a ~200K-token safety margin below
// the model's 1M context window.
func EstimateTokens(t Thread) int {
	n := len(t.Summary)
	for _, m := range t.Msgs {
		n += estimateMsgBytes(m)
	}
	return n / bytesPerToken
}

// TrimToTokenLimit drops the oldest messages until msgs fits within maxTokens
// (estimated at 4 bytes/token), advancing the cut to a RoleUser boundary so an
// assistant tool-call message is never separated from its tool-result messages.
// The retained suffix is cloned so dropped messages are freed for GC instead of
// staying pinned in the original backing array.
func TrimToTokenLimit(msgs []Message, maxTokens int) []Message {
	if maxTokens <= 0 || len(msgs) <= 1 {
		return msgs
	}
	total := 0
	for _, m := range msgs {
		total += estimateMsgBytes(m)
	}
	maxBytes := maxTokens * bytesPerToken
	if total <= maxBytes {
		return msgs
	}
	cut := findTokenTrimIndex(msgs, total-maxBytes)
	if cut <= 0 || cut >= len(msgs) {
		return msgs
	}
	return slices.Clone(msgs[cut:])
}

func findTokenTrimIndex(msgs []Message, needDrop int) int {
	dropped := 0
	cut := 0
	for i := 0; i < len(msgs)-1 && dropped < needDrop; i++ {
		dropped += estimateMsgBytes(msgs[i])
		cut = i + 1
	}
	for cut < len(msgs)-1 && msgs[cut].Role != RoleUser {
		cut++
	}
	return cut
}

func estimateMsgBytes(m Message) int {
	n := len(m.Role) + len(m.Content) + 16
	for _, tc := range m.ToolCalls {
		n += len(tc.ID) + len(tc.Type) + len(tc.Function.Name) + len(tc.Function.Arguments) + 32
	}
	if m.Role == RoleTool {
		n += len(m.ToolCallID)
	}
	return n
}

// TruncateToolResult bounds a tool output on a valid UTF-8 boundary before
// persisting it to state.json.
func TruncateToolResult(s string) string {
	if len(s) <= MaxToolResultChars {
		return s
	}
	note := fmt.Sprintf("\n\n[truncated from %d chars]", len(s))
	room := max(MaxToolResultChars-len(note), 0)
	return truncateUTF8(s, room) + note
}

func truncateUTF8(s string, maxBytes int) string {
	if maxBytes <= 0 {
		return ""
	}
	if len(s) <= maxBytes {
		return s
	}
	cut := maxBytes
	for cut > 0 && !utf8.RuneStart(s[cut]) {
		cut--
	}
	return s[:cut]
}

// MsgToTranscriptLine renders one Message as a compact single-line summary for
// thread summarization and the nightly maintenance digest.
func MsgToTranscriptLine(m Message) string {
	switch m.Role {
	case RoleTool:
		return fmt.Sprintf("tool (%s): %s", m.ToolCallID, m.Content)
	case RoleAssistant:
		return formatAssistantLine(m)
	case RoleUser:
		who := m.Sender
		if who == "" {
			who = RoleUser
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
	next = append(next, Message{Role: RoleAssistant, Content: summary})
	next = append(next, thread.Msgs[finalIdx:]...)
	thread.Msgs = next
}

// SummarizeThread folds the older half of thread.Msgs into thread.Summary when
// EstimateTokens exceeds TokenThreshold. Splitting on a RoleUser boundary
// guarantees no tool-call sequence is split across the summary boundary, and
// cloning the retained suffix releases the summarized prefix for GC.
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
	thread.Msgs = slices.Clone(thread.Msgs[splitIdx:])
	return nil
}

func findSummarySplit(msgs []Message, targetTokens int) int {
	targetBytes := targetTokens * bytesPerToken
	runningBytes := 0
	for i, m := range msgs {
		if m.Role == RoleUser && runningBytes > targetBytes {
			return i
		}
		runningBytes += estimateMsgBytes(m)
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
			{Role: RoleSystem, Content: instruction},
			{Role: RoleUser, Content: sb.String()},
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
	slog.Info("llm message", "role", RoleAssistant, "purpose", "summarize", "model", model, "content_len", len(summary))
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
		if a.Role != RoleAssistant || len(a.ToolCalls) == 0 {
			return 0, false
		}
		var ok bool
		j, ok = advanceToolResults(msgs, j+1, a.ToolCalls)
		if !ok || j >= len(msgs) {
			return 0, false
		}
		next := msgs[j]
		if next.Role != RoleAssistant {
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
		if idx >= len(msgs) || msgs[idx].Role != RoleTool || msgs[idx].ToolCallID != tc.ID {
			return 0, false
		}
		idx++
	}
	return idx, true
}
