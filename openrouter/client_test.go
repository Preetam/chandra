package openrouter

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestIs429Code(t *testing.T) {
	if !is429Code(float64(429)) {
		t.Fatal("float64 429")
	}
	if !is429Code(429) {
		t.Fatal("int 429")
	}
	if is429Code(float64(500)) {
		t.Fatal("500 should not be 429")
	}
}

func TestAssistantToolCallPreservesID(t *testing.T) {
	raw := []byte(`{"role":"assistant","content":null,"tool_calls":[{"id":"call_abc","type":"function","function":{"name":"read_always","arguments":"{}"}}]}`)
	var msg Message
	if err := json.Unmarshal(raw, &msg); err != nil {
		t.Fatal(err)
	}
	if msg.Content != "" {
		t.Fatalf("null content should decode as empty, got %q", msg.Content)
	}
	if len(msg.ToolCalls) != 1 || msg.ToolCalls[0].ID != "call_abc" {
		t.Fatalf("tool call: %+v", msg.ToolCalls)
	}
	out, err := json.Marshal(msg)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(out), `"tool_call_id"`) && !strings.Contains(string(out), `"id":"call_abc"`) {
		t.Fatalf("id missing from %s", out)
	}
}

func TestIsRateLimitHTTP(t *testing.T) {
	if !isRateLimitHTTP(429, nil) {
		t.Fatal("http 429")
	}
	if !isRateLimitHTTP(200, &APIError{Message: "x", Code: float64(429)}) {
		t.Fatal("json code 429")
	}
	if isRateLimitHTTP(200, &APIError{Message: "x", Code: float64(400)}) {
		t.Fatal("400 not rate limit")
	}
}
