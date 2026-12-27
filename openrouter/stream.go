package openrouter

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"slices"
	"strings"
)

// StreamEvent is one increment of a completion that is still being generated.
type StreamEvent struct {
	// Reasoning is newly generated reasoning text.
	Reasoning string
	// SourceURL is a page that a server-side web search just returned.
	SourceURL string
}

// maxStreamLineBytes bounds one SSE line. A server tool's whole result arrives
// in a single reasoning_details chunk, so a line can run to megabytes.
const maxStreamLineBytes = 16 << 20

type streamChunk struct {
	Model    string    `json:"model"`
	Provider string    `json:"provider"`
	Usage    *Usage    `json:"usage"`
	Error    *APIError `json:"error"`
	Choices  []struct {
		FinishReason string      `json:"finish_reason"`
		Delta        streamDelta `json:"delta"`
	} `json:"choices"`
}

type streamDelta struct {
	Content          string           `json:"content"`
	Reasoning        string           `json:"reasoning"`
	ReasoningDetails []map[string]any `json:"reasoning_details"`
	ToolCalls        []streamToolCall `json:"tool_calls"`
	Annotations      []struct {
		URLCitation struct {
			URL string `json:"url"`
		} `json:"url_citation"`
	} `json:"annotations"`
}

// streamToolCall is one fragment of a tool call. The first fragment for an
// index carries the id and name; later ones append to the arguments.
type streamToolCall struct {
	Index    int          `json:"index"`
	ID       string       `json:"id"`
	Type     string       `json:"type"`
	Function FunctionCall `json:"function"`
}

// ChatCompletionStream is ChatCompletion over server-sent events: it reports
// reasoning and sources to onEvent as they arrive and returns the same response
// a non-streaming call would. It does not retry; a caller that needs the
// rate-limit retries falls back to ChatCompletion.
func (c *Client) ChatCompletionStream(ctx context.Context, req *ChatCompletionRequest,
	onEvent func(StreamEvent)) (*ChatCompletionResponse, error) {
	if err := c.validateChatReq(req); err != nil {
		return nil, err
	}

	streamReq := *req
	streamReq.Stream = true

	resp, err := c.post(ctx, "/chat/completions", &streamReq)
	if err != nil {
		return nil, err
	}
	defer func() { _ = resp.Body.Close() }()

	// A request rejected before generation starts is answered with a JSON body.
	if resp.StatusCode != http.StatusOK || !strings.HasPrefix(resp.Header.Get("Content-Type"), "text/event-stream") {
		raw, _ := io.ReadAll(io.LimitReader(resp.Body, maxResponseBytes))
		return nil, fmt.Errorf("openrouter: stream not started: HTTP %d: %s", resp.StatusCode, truncateBody(raw))
	}

	if onEvent == nil {
		onEvent = func(StreamEvent) {}
	}

	acc := streamAccumulator{calls: map[int]*ToolCall{}, onEvent: onEvent}
	if err := acc.read(resp.Body); err != nil {
		return nil, err
	}

	return acc.response()
}

// streamAccumulator assembles stream chunks into the response a non-streaming
// call would have returned.
type streamAccumulator struct {
	onEvent   func(StreamEvent)
	out       ChatCompletionResponse
	content   strings.Builder
	reasoning strings.Builder
	details   []map[string]any
	calls     map[int]*ToolCall
	finish    string
	started   bool
}

func (a *streamAccumulator) read(body io.Reader) error {
	lines := bufio.NewScanner(body)
	lines.Buffer(make([]byte, 0, 64<<10), maxStreamLineBytes)

	for lines.Scan() {
		// Blank separators and ": OPENROUTER PROCESSING" keep-alives carry no data.
		data, ok := bytes.CutPrefix(lines.Bytes(), []byte("data:"))
		if !ok {
			continue
		}

		data = bytes.TrimSpace(data)
		if string(data) == "[DONE]" {
			break
		}

		var chunk streamChunk
		if err := json.Unmarshal(data, &chunk); err != nil {
			return fmt.Errorf("openrouter: decode stream chunk: %w", err)
		}

		// A provider that fails mid-generation reports it as a chunk, not a status.
		if chunk.Error != nil {
			return fmt.Errorf("%s", formatAPIError(chunk.Error))
		}

		a.add(chunk)
	}

	if err := lines.Err(); err != nil {
		return fmt.Errorf("openrouter: read stream: %w", err)
	}

	return nil
}

func (a *streamAccumulator) add(chunk streamChunk) {
	if chunk.Model != "" {
		a.out.Model = chunk.Model
	}

	if chunk.Provider != "" {
		a.out.Provider = chunk.Provider
	}

	if chunk.Usage != nil {
		a.out.Usage = chunk.Usage
	}

	for _, choice := range chunk.Choices {
		a.started = true
		if choice.FinishReason != "" {
			a.finish = choice.FinishReason
		}

		a.addDelta(choice.Delta)
	}
}

func (a *streamAccumulator) addDelta(d streamDelta) {
	a.content.WriteString(d.Content)

	if d.Reasoning != "" {
		a.reasoning.WriteString(d.Reasoning)
		a.onEvent(StreamEvent{Reasoning: d.Reasoning})
	}

	for _, detail := range d.ReasoningDetails {
		a.addReasoningDetail(detail)
	}

	for _, tc := range d.ToolCalls {
		a.addToolCall(tc)
	}

	for _, an := range d.Annotations {
		if an.URLCitation.URL != "" {
			a.onEvent(StreamEvent{SourceURL: an.URLCitation.URL})
		}
	}
}

// addReasoningDetail appends one streamed reasoning_details element. Providers
// that stream plain reasoning token by token send one reasoning.text element
// per token, all with the same index. Those are a single block, so consecutive
// ones are joined to rebuild what a non-streaming response carries.
func (a *streamAccumulator) addReasoningDetail(next map[string]any) {
	if len(a.details) == 0 {
		a.details = append(a.details, next)
		return
	}

	prev := a.details[len(a.details)-1]
	sameBlock := next["type"] == "reasoning.text" && prev["type"] == "reasoning.text" &&
		next["index"] != nil && next["index"] == prev["index"]
	if !sameBlock {
		a.details = append(a.details, next)
		return
	}

	prevText, _ := prev["text"].(string)
	nextText, _ := next["text"].(string)

	// Fields other than the text, such as a signature, arrive on a later piece.
	for k, v := range next {
		if v != nil {
			prev[k] = v
		}
	}

	prev["text"] = prevText + nextText
}

func (a *streamAccumulator) addToolCall(tc streamToolCall) {
	call := a.calls[tc.Index]
	if call == nil {
		call = &ToolCall{}
		a.calls[tc.Index] = call
	}

	if tc.ID != "" {
		call.ID = tc.ID
	}

	if tc.Type != "" {
		call.Type = tc.Type
	}

	call.Function.Name += tc.Function.Name
	call.Function.Arguments += tc.Function.Arguments
}

func (a *streamAccumulator) response() (*ChatCompletionResponse, error) {
	if !a.started {
		return nil, fmt.Errorf("openrouter: stream ended with no choices")
	}

	msg := Message{Role: "assistant", Content: a.content.String(), Reasoning: a.reasoning.String()}

	if len(a.details) > 0 {
		raw, err := json.Marshal(a.details)
		if err != nil {
			return nil, fmt.Errorf("openrouter: encode reasoning details: %w", err)
		}

		msg.ReasoningDetails = raw
	}

	// Server-side tool calls take an index but are never surfaced, so the
	// indexes that do arrive can have gaps.
	indexes := make([]int, 0, len(a.calls))
	for i := range a.calls {
		indexes = append(indexes, i)
	}

	slices.Sort(indexes)

	for _, i := range indexes {
		msg.ToolCalls = append(msg.ToolCalls, *a.calls[i])
	}

	a.out.Choices = []Choice{{Message: msg, FinishReason: a.finish}}

	return &a.out, nil
}
