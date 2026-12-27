package openrouter

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// streamFrom answers req with body and returns what the client assembled, the
// events it reported, and the request body it sent.
func streamFrom(t *testing.T, req *ChatCompletionRequest, contentType, body string) (*ChatCompletionResponse, []StreamEvent, string, error) {
	t.Helper()

	var sent string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		assert.Equal(t, "/responses", r.URL.Path)

		raw, _ := io.ReadAll(r.Body)
		sent = string(raw)

		w.Header().Set("Content-Type", contentType)
		_, _ = io.WriteString(w, body)
	}))
	t.Cleanup(srv.Close)

	var events []StreamEvent
	client := &Client{APIKey: "k", BaseURL: srv.URL}
	resp, err := client.ChatCompletionStream(t.Context(), req, func(ev StreamEvent) { events = append(events, ev) })

	return resp, events, sent, err
}

func fixture(t *testing.T, name string) string {
	t.Helper()

	body, err := os.ReadFile("testdata/" + name)
	require.NoError(t, err)

	return string(body)
}

// The .sse fixtures are real provider streams recorded for neutral prompts, so
// these scenarios pin the client to the wire format the provider actually sends.
func TestChatCompletionStream(t *testing.T) {
	req := &ChatCompletionRequest{Model: "m", Messages: []Message{{Role: "user", Content: "hi"}}}

	t.Run("reports reasoning piece by piece and returns the tool calls", func(t *testing.T) {
		resp, events, _, err := streamFrom(t, req, "text/event-stream", fixture(t, "responses_local_tools.sse"))
		require.NoError(t, err)
		require.Len(t, resp.Choices, 1)

		msg := resp.Choices[0].Message
		assert.Equal(t, "tool_calls", resp.Choices[0].FinishReason)
		assert.Equal(t, 894, resp.Usage.PromptTokens)
		assert.Equal(t, 38, resp.Usage.CompletionTokensDetails.ReasoningTokens)
		assert.InDelta(t, 0.00013315, resp.Usage.Cost, 1e-12)

		var streamed strings.Builder
		for _, ev := range events {
			streamed.WriteString(ev.Reasoning)
		}
		assert.Greater(t, len(events), 10, "reasoning must arrive in pieces, not once at the end")
		assert.NotEmpty(t, msg.Reasoning)
		assert.Equal(t, msg.Reasoning+"\n", streamed.String())

		require.Len(t, msg.ToolCalls, 2)
		assert.Equal(t, ToolCall{
			ID: "chatcmpl-tool-8969e121163b17aa", Type: "function",
			Function: FunctionCall{Name: "eval", Arguments: `{"expression": "1234*5678"}`},
		}, msg.ToolCalls[0])
		assert.Equal(t, FunctionCall{Name: "note", Arguments: `{"text": "probe ok"}`}, msg.ToolCalls[1].Function)
	})

	// A web search runs inside the request. Its result comes back as opaque
	// reasoning, in order, which the next round needs in order to see it.
	t.Run("keeps a search result and reports the query", func(t *testing.T) {
		resp, events, _, err := streamFrom(t, req, "text/event-stream", fixture(t, "responses_search.sse"))
		require.NoError(t, err)

		msg := resp.Choices[0].Message
		var details []reasoningDetail
		require.NoError(t, json.Unmarshal(msg.ReasoningDetails, &details))

		var kinds []string
		for _, d := range details {
			kinds = append(kinds, d.Type)
		}
		assert.Equal(t, []string{detailText, detailEncrypted, detailEncrypted, detailText}, kinds)
		assert.NotEmpty(t, details[1].Data)

		assert.Contains(t, events, StreamEvent{SearchQuery: "Eiffel Tower height in metres including antennas"})
		assert.Contains(t, msg.Content, "330 metres")
		require.Len(t, msg.ToolCalls, 1)
		assert.Equal(t, "note", msg.ToolCalls[0].Function.Name)
	})

	t.Run("reports a page read", func(t *testing.T) {
		resp, events, _, err := streamFrom(t, req, "text/event-stream", fixture(t, "responses_fetch.sse"))
		require.NoError(t, err)

		assert.Equal(t, "stop", resp.Choices[0].FinishReason)
		assert.Contains(t, resp.Choices[0].Message.Content, "Example Domain")
		assert.Contains(t, events, StreamEvent{PageURL: "https://example.com/"})
	})

	t.Run("fails instead of returning a partial response", func(t *testing.T) {
		partial := `data: {"type":"response.output_text.delta","delta":"par"}` + "\n\n"
		for name, tc := range map[string]struct{ contentType, body string }{
			"a JSON error instead of a stream": {"application/json", `{"error":{"code":429,"message":"slow down"}}`},
			"an error event":                   {"text/event-stream", partial + `data: {"type":"error","message":"upstream died"}` + "\n\n"},
			"a failed response":                {"text/event-stream", partial + `data: {"type":"response.failed","response":{"error":{"code":"server_error","message":"upstream died"}}}` + "\n\n"},
			"a response cut short":             {"text/event-stream", partial + `data: {"type":"response.incomplete","response":{"incomplete_details":{"reason":"max_output_tokens"}}}` + "\n\n"},
			"a stream that just stops":         {"text/event-stream", partial + "data: [DONE]\n\n"},
			"a malformed event":                {"text/event-stream", "data: {not json\n\n"},
		} {
			resp, _, _, err := streamFrom(t, req, tc.contentType, tc.body)
			assert.Error(t, err, name)
			assert.Nil(t, resp, name)
		}
	})
}

func TestChatCompletionStreamRequest(t *testing.T) {
	sentFor := func(t *testing.T, req *ChatCompletionRequest) map[string]json.RawMessage {
		t.Helper()

		_, _, sent, err := streamFrom(t, req, "text/event-stream", fixture(t, "responses_local_tools.sse"))
		require.NoError(t, err)

		var body map[string]json.RawMessage
		require.NoError(t, json.Unmarshal([]byte(sent), &body))

		return body
	}

	t.Run("sends the conversation as input items in order", func(t *testing.T) {
		body := sentFor(t, &ChatCompletionRequest{Model: "m", Messages: []Message{
			{Role: "system", Content: "Be brief."},
			{Role: "user", Content: "What is this?", Images: []ImageInput{{URL: "data:image/png;base64,AA"}}},
			{
				Role: "assistant", Reasoning: "First.Second.",
				ReasoningDetails: json.RawMessage(`[{"type":"reasoning.text","text":"First."},{"type":"reasoning.encrypted","id":"rs_1","data":"opaque"},{"type":"reasoning.text","text":"Second."}]`),
				ToolCalls:        []ToolCall{{ID: "c1", Type: "function", Function: FunctionCall{Name: "read_file", Arguments: `{"path":"a.pdf"}`}}},
			},
			{Role: "tool", ToolCallID: "c1", Name: "read_file", Content: "Attached.", Files: []FileInput{{Filename: "a.pdf", DataURL: "data:application/pdf;base64,AA"}}},
			{Role: "assistant", Content: "A form."},
		}})

		assert.JSONEq(t, `[
			{"type":"message","role":"system","content":"Be brief."},
			{"type":"message","role":"user","content":[
				{"type":"input_text","text":"What is this?"},
				{"type":"input_image","detail":"auto","image_url":"data:image/png;base64,AA"}]},
			{"type":"reasoning","summary":[],"content":[{"type":"reasoning_text","text":"First."}]},
			{"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":"opaque"},
			{"type":"reasoning","summary":[],"content":[{"type":"reasoning_text","text":"Second."}]},
			{"type":"function_call","call_id":"c1","name":"read_file","arguments":"{\"path\":\"a.pdf\"}"},
			{"type":"function_call_output","call_id":"c1","output":[
				{"type":"input_text","text":"Attached."},
				{"type":"input_file","filename":"a.pdf","file_data":"data:application/pdf;base64,AA"}]},
			{"type":"message","role":"assistant","content":"A form."}
		]`, string(body["input"]))
		assert.JSONEq(t, `true`, string(body["stream"]))
	})

	// A round that fell back to /chat/completions may leave the text only here.
	t.Run("keeps reasoning that has no details", func(t *testing.T) {
		body := sentFor(t, &ChatCompletionRequest{Model: "m", Messages: []Message{
			{Role: "assistant", Content: "Done.", Reasoning: "Plain."},
		}})

		assert.JSONEq(t, `[
			{"type":"reasoning","summary":[],"content":[{"type":"reasoning_text","text":"Plain."}]},
			{"type":"message","role":"assistant","content":"Done."}
		]`, string(body["input"]))
	})

	// Leaving strict out renders a different prompt from /chat/completions, which
	// would stop the two endpoints from sharing a prefix cache.
	t.Run("states strict=false on function tools only", func(t *testing.T) {
		budget := 5
		body := sentFor(t, &ChatCompletionRequest{
			Model: "m", Messages: []Message{{Role: "user", Content: "hi"}}, ToolChoice: "auto", MaxToolCalls: &budget,
			Tools: []Tool{
				{Type: "function", Function: &ToolFunction{Name: "eval", Description: "Math.", Parameters: map[string]any{"type": "object"}}},
				{Type: "openrouter:web_search", Parameters: map[string]any{"max_uses": 3}},
			},
		})

		assert.JSONEq(t, `[
			{"type":"function","name":"eval","description":"Math.","parameters":{"type":"object"},"strict":false},
			{"type":"openrouter:web_search","parameters":{"max_uses":3}}
		]`, string(body["tools"]))
		assert.JSONEq(t, `5`, string(body["max_tool_calls"]))
	})
}
