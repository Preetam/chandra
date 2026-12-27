package openrouter

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// streamFrom answers one request with body and returns what the client assembled,
// the events it reported, and the request body it sent.
func streamFrom(t *testing.T, contentType, body string) (*ChatCompletionResponse, []StreamEvent, string, error) {
	t.Helper()

	var sent string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		sent = string(raw)

		w.Header().Set("Content-Type", contentType)
		_, _ = io.WriteString(w, body)
	}))
	t.Cleanup(srv.Close)

	var events []StreamEvent
	client := &Client{APIKey: "k", BaseURL: srv.URL}
	req := &ChatCompletionRequest{Model: "m", Messages: []Message{{Role: "user", Content: "hi"}}}
	resp, err := client.ChatCompletionStream(t.Context(), req, func(ev StreamEvent) { events = append(events, ev) })

	require.False(t, req.Stream, "the caller's request must not be modified")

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
	t.Run("assembles tool calls from fragments", func(t *testing.T) {
		resp, events, sent, err := streamFrom(t, "text/event-stream", fixture(t, "stream_local_tool.sse"))
		require.NoError(t, err)
		require.Len(t, resp.Choices, 1)

		msg := resp.Choices[0].Message
		assert.Contains(t, sent, `"stream":true`)
		assert.Equal(t, "Cloudflare", resp.Provider)
		assert.Equal(t, "tool_calls", resp.Choices[0].FinishReason)
		assert.InDelta(t, 0.000036475, resp.Usage.Cost, 1e-12)
		assert.Equal(t, "The user wants me to call both tools in one block.", msg.Reasoning)
		assert.Equal(t, []StreamEvent{{Reasoning: msg.Reasoning}}, events)

		require.Len(t, msg.ToolCalls, 2)
		assert.Equal(t, FunctionCall{Name: "eval", Arguments: `{"expression": "1234*5678"}`}, msg.ToolCalls[0].Function)
		assert.Equal(t, FunctionCall{Name: "note", Arguments: `{"text": "probe ok"}`}, msg.ToolCalls[1].Function)
		assert.Equal(t, "chatcmpl-tool-8c8fdc6d04a4b424", msg.ToolCalls[0].ID)
		assert.Equal(t, "function", msg.ToolCalls[1].Type)
	})

	// A web search runs inside the request. Its result arrives as one opaque
	// reasoning_details element, which the next round needs in order to see it.
	t.Run("keeps a server tool result and reports its sources", func(t *testing.T) {
		resp, events, _, err := streamFrom(t, "text/event-stream", fixture(t, "stream_search_tool.sse"))
		require.NoError(t, err)

		msg := resp.Choices[0].Message
		var details []map[string]any
		require.NoError(t, json.Unmarshal(msg.ReasoningDetails, &details))
		require.Len(t, details, 1)
		assert.Equal(t, "reasoning.encrypted", details[0]["type"])
		assert.NotEmpty(t, details[0]["data"])

		require.Len(t, msg.ToolCalls, 1)
		assert.Equal(t, "note", msg.ToolCalls[0].Function.Name)
		assert.JSONEq(t, `{"text": "Eiffel Tower height including antennas: 330 metres (source: official toureiffel.paris site; height reached on 15 March 2022 with the addition of a 6 m DAB+ digital radio antenna)."}`, msg.ToolCalls[0].Function.Arguments)
		assert.NotEmpty(t, msg.Content)

		var sources []string
		for _, ev := range events {
			if ev.SourceURL != "" {
				sources = append(sources, ev.SourceURL)
			}
		}
		assert.Len(t, sources, 3)
	})

	// Other providers stream plain reasoning one token per element.
	t.Run("joins token-by-token reasoning into one block", func(t *testing.T) {
		body := `data: {"choices":[{"delta":{"reasoning":"We","reasoning_details":[{"type":"reasoning.text","text":"We","format":"unknown","index":0}]}}]}

data: {"choices":[{"delta":{"reasoning":" compare","reasoning_details":[{"type":"reasoning.text","text":" compare","format":"unknown","index":0}]}}]}

data: {"choices":[{"delta":{"reasoning_details":[{"type":"reasoning.text","text":".","signature":"sig","index":0}]}}]}

data: {"choices":[{"delta":{"reasoning_details":[{"type":"reasoning.encrypted","data":"opaque"}]}}]}

data: {"choices":[{"delta":{"reasoning_details":[{"type":"reasoning.text","text":"Again","index":0}]},"finish_reason":"stop"}]}

data: [DONE]

`
		resp, events, _, err := streamFrom(t, "text/event-stream", body)
		require.NoError(t, err)

		msg := resp.Choices[0].Message
		assert.Equal(t, "We compare", msg.Reasoning)
		assert.Equal(t, []StreamEvent{{Reasoning: "We"}, {Reasoning: " compare"}}, events)
		assert.JSONEq(t, `[
			{"type":"reasoning.text","text":"We compare.","format":"unknown","signature":"sig","index":0},
			{"type":"reasoning.encrypted","data":"opaque"},
			{"type":"reasoning.text","text":"Again","index":0}
		]`, string(msg.ReasoningDetails))
	})

	t.Run("fails instead of returning a partial response", func(t *testing.T) {
		for name, tc := range map[string]struct{ contentType, body string }{
			"a JSON error instead of a stream": {"application/json", `{"error":{"code":429,"message":"slow down"}}`},
			"an error chunk mid-stream":        {"text/event-stream", "data: {\"choices\":[{\"delta\":{\"content\":\"par\"}}]}\n\ndata: {\"error\":{\"code\":502,\"message\":\"upstream died\"}}\n\n"},
			"a stream with no choices":         {"text/event-stream", ": OPENROUTER PROCESSING\n\ndata: [DONE]\n\n"},
			"a malformed chunk":                {"text/event-stream", "data: {not json\n\n"},
		} {
			resp, _, _, err := streamFrom(t, tc.contentType, tc.body)
			assert.Error(t, err, name)
			assert.Nil(t, resp, name)
		}
	})
}
