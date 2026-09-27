package main

import (
	"strings"
	"testing"

	"github.com/Preetam/chandra/openrouter"
)

func toolCall(id, name string) openrouter.ToolCall {
	return openrouter.ToolCall{
		ID:       id,
		Type:     "function",
		Function: openrouter.FunctionCall{Name: name, Arguments: "{}"},
	}
}

func TestFindFirstCompressibleToolBlockSingleRound(t *testing.T) {
	msgs := []Msg{
		{Role: "user", Content: "hi"},
		{Role: "assistant", Content: "", ToolCalls: []openrouter.ToolCall{toolCall("call_1", "read_always")}},
		{Role: "tool", ToolCallID: "call_1", Content: "ok"},
		{Role: "assistant", Content: "done"},
	}
	start, final, ok := findFirstCompressibleToolBlock(msgs)
	if !ok || start != 1 || final != 3 {
		t.Fatalf("got start=%d final=%d ok=%v", start, final, ok)
	}
}

func TestFindFirstCompressibleToolBlockMultiRound(t *testing.T) {
	msgs := []Msg{
		{Role: "user", Content: "go"},
		{Role: "assistant", Content: "", ToolCalls: []openrouter.ToolCall{toolCall("a", "read_always")}},
		{Role: "tool", ToolCallID: "a", Content: "1"},
		{Role: "assistant", Content: "", ToolCalls: []openrouter.ToolCall{toolCall("b", "search_memories")}},
		{Role: "tool", ToolCallID: "b", Content: "2"},
		{Role: "assistant", Content: "final"},
	}
	start, final, ok := findFirstCompressibleToolBlock(msgs)
	if !ok || start != 1 || final != 5 {
		t.Fatalf("got start=%d final=%d ok=%v", start, final, ok)
	}
}

func TestTruncateToolResultForPersist(t *testing.T) {
	s := strings.Repeat("x", maxToolResultChars+100)
	out := truncateToolResultForPersist(s)
	if len(out) > maxToolResultChars+50 {
		t.Fatalf("expected truncation, len=%d", len(out))
	}
	if !strings.Contains(out, "truncated from") {
		t.Fatal("missing truncation note")
	}
}
