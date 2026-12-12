package openrouter

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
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
	if strings.Contains(string(out), `"content"`) {
		t.Fatalf("empty content should be omitted: %s", out)
	}
}

func TestMessageImageContentMarshalsAsParts(t *testing.T) {
	msg := Message{Role: "user", Content: "look", Images: []ImageInput{{URL: "data:image/jpeg;base64,aaaa"}}}
	out, err := json.Marshal(msg)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(out), `"type":"text"`) || !strings.Contains(string(out), `"type":"image_url"`) {
		t.Fatalf("parts missing: %s", out)
	}
	var back Message
	if err := json.Unmarshal(out, &back); err != nil {
		t.Fatal(err)
	}
	if back.Content != "look" || len(back.Images) != 1 || back.Images[0].URL != "data:image/jpeg;base64,aaaa" {
		t.Fatalf("round trip %+v", back)
	}
}

func TestMessagePDFContentMarshalsAsFilePart(t *testing.T) {
	msg := Message{Role: "tool", Content: "PDF is attached.", Files: []FileInput{{
		Filename: "a.pdf",
		DataURL:  "data:application/pdf;base64,JVBERg==",
	}}}
	out, err := json.Marshal(msg)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(out), `"type":"file"`) || !strings.Contains(string(out), `"file_data"`) {
		t.Fatalf("file part missing: %s", out)
	}
	var back Message
	if err := json.Unmarshal(out, &back); err != nil {
		t.Fatal(err)
	}
	if len(back.Files) != 1 || back.Files[0].Filename != "a.pdf" {
		t.Fatalf("round trip %+v", back)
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

func TestReasoningRoundTripsWithoutEnteringContent(t *testing.T) {
	raw := []byte(`{"role":"assistant","content":"nine","reasoning":"checked the page","reasoning_details":[{"type":"reasoning.text"}]}`)
	var msg Message
	if err := json.Unmarshal(raw, &msg); err != nil {
		t.Fatal(err)
	}
	if msg.Content != "nine" || msg.Reasoning != "checked the page" {
		t.Fatalf("%+v", msg)
	}
	out, err := json.Marshal(msg)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(out), `"reasoning":"checked the page"`) || strings.Contains(string(out), "checked the page") && strings.Count(string(out), "checked the page") != 1 {
		t.Fatalf("%s", out)
	}
}

func TestServerToolOmitsFunction(t *testing.T) {
	req := ChatCompletionRequest{
		Model: "m",
		Tools: []Tool{{
			Type:       "openrouter:web_search",
			Parameters: map[string]any{"max_uses": 3},
		}},
		Reasoning: &ReasoningConfig{Enabled: true, Effort: "high"},
	}
	out, err := json.Marshal(req)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(out), `"function"`) {
		t.Fatalf("function should be omitted: %s", out)
	}
	if !strings.Contains(string(out), `"type":"openrouter:web_search"`) || !strings.Contains(string(out), `"enabled":true`) || !strings.Contains(string(out), `"effort":"high"`) {
		t.Fatalf("%s", out)
	}
}

func TestTranscribePostsOggToWhisperTurbo(t *testing.T) {
	var got transcriptionRequest
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/audio/transcriptions" {
			t.Errorf("path %s", r.URL.Path)
		}
		if r.Header.Get("Authorization") != "Bearer test-key" {
			t.Errorf("auth %s", r.Header.Get("Authorization"))
		}
		if err := json.NewDecoder(r.Body).Decode(&got); err != nil {
			t.Error(err)
		}
		_, _ = fmt.Fprint(w, `{"text":" pick up coffee beans "}`)
	}))
	t.Cleanup(srv.Close)

	c := &Client{APIKey: "test-key", BaseURL: srv.URL, HTTPClient: srv.Client()}
	text, err := c.Transcribe(context.Background(), []byte("OggS-audio"), "ogg")
	if err != nil {
		t.Fatal(err)
	}
	if text != "pick up coffee beans" {
		t.Fatalf("text %q", text)
	}
	if got.Model != WhisperTurbo {
		t.Fatalf("model %s", got.Model)
	}
	if got.InputAudio.Format != "ogg" {
		t.Fatalf("format %s", got.InputAudio.Format)
	}
	raw, err := base64.StdEncoding.DecodeString(got.InputAudio.Data)
	if err != nil {
		t.Fatal(err)
	}
	if string(raw) != "OggS-audio" {
		t.Fatalf("audio %q", raw)
	}
}
