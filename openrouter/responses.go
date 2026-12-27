package openrouter

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
)

// StreamEvent is one increment of a completion that is still being generated.
// Exactly one field is set.
type StreamEvent struct {
	// Reasoning is newly generated reasoning text.
	Reasoning string
	// SearchQuery is a server-side web search that just finished.
	SearchQuery string
	// PageURL is a page that a server-side fetch just read.
	PageURL string
}

// maxStreamLineBytes bounds one SSE line. The final event repeats the whole
// response, server tool results included, so a line can run to megabytes.
const maxStreamLineBytes = 16 << 20

// ChatCompletionStream is ChatCompletion that also reports the model's reasoning
// and server-side tool use to onEvent while they happen. It does not retry; a
// caller that needs the rate-limit retries falls back to ChatCompletion.
//
// It goes through POST /responses because /chat/completions withholds all
// reasoning until the model has finished thinking whenever a server tool is
// declared. Both endpoints render the same prompt, so they share one prefix
// cache and a conversation can move between them.
func (c *Client) ChatCompletionStream(ctx context.Context, req *ChatCompletionRequest,
	onEvent func(StreamEvent)) (*ChatCompletionResponse, error) {
	if err := c.validateChatReq(req); err != nil {
		return nil, err
	}

	body, err := newResponsesRequest(req)
	if err != nil {
		return nil, err
	}

	resp, err := c.post(ctx, "/responses", body)
	if err != nil {
		return nil, err
	}
	defer func() { _ = resp.Body.Close() }()

	// A request rejected before generation starts is answered with a JSON body.
	if resp.StatusCode != http.StatusOK || !strings.HasPrefix(resp.Header.Get("Content-Type"), "text/event-stream") {
		raw, _ := io.ReadAll(io.LimitReader(resp.Body, maxResponseBytes))
		return nil, fmt.Errorf("openrouter: stream not started: HTTP %d: %s", resp.StatusCode, truncateBody(raw))
	}

	result, err := readResponsesStream(resp.Body, onEvent)
	if err != nil {
		return nil, err
	}

	return result.chatResponse()
}

// The request side: a chat request as a list of Responses input items.

type responsesRequest struct {
	Model           string           `json:"model"`
	Input           []any            `json:"input"`
	Tools           []responsesTool  `json:"tools,omitempty"`
	ToolChoice      any              `json:"tool_choice,omitempty"`
	Temperature     *float64         `json:"temperature,omitempty"`
	MaxOutputTokens *int             `json:"max_output_tokens,omitempty"`
	MaxToolCalls    *int             `json:"max_tool_calls,omitempty"`
	Reasoning       *ReasoningConfig `json:"reasoning,omitempty"`
	Provider        *ProviderConfig  `json:"provider,omitempty"`
	Stream          bool             `json:"stream"`
}

type responsesTool struct {
	Type        string `json:"type"`
	Name        string `json:"name,omitempty"`
	Description string `json:"description,omitempty"`
	Parameters  any    `json:"parameters,omitempty"`
	Strict      *bool  `json:"strict,omitempty"`
}

type responsesMessage struct {
	Type    string `json:"type"`
	Role    string `json:"role"`
	Content any    `json:"content"` // a string, or []responsesPart with attachments
}

type responsesPart struct {
	Type     string `json:"type"`
	Text     string `json:"text,omitempty"`
	Detail   string `json:"detail,omitempty"`
	ImageURL string `json:"image_url,omitempty"`
	Filename string `json:"filename,omitempty"`
	FileData string `json:"file_data,omitempty"`
}

type responsesReasoning struct {
	Type             string          `json:"type"`
	ID               string          `json:"id,omitempty"`
	Summary          []string        `json:"summary"` // required, always empty here
	Content          []responsesPart `json:"content,omitempty"`
	EncryptedContent string          `json:"encrypted_content,omitempty"`
}

type responsesCall struct {
	Type      string `json:"type"`
	CallID    string `json:"call_id"`
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type responsesCallOutput struct {
	Type   string `json:"type"`
	CallID string `json:"call_id"`
	Output any    `json:"output"` // a string, or []responsesPart with attachments
}

// reasoningDetail is one element of a chat message's reasoning_details.
type reasoningDetail struct {
	Type string `json:"type"`
	ID   string `json:"id,omitempty"`
	Text string `json:"text,omitempty"`
	Data string `json:"data,omitempty"`
}

const (
	detailText      = "reasoning.text"
	detailEncrypted = "reasoning.encrypted"
)

func newResponsesRequest(req *ChatCompletionRequest) (*responsesRequest, error) {
	out := &responsesRequest{
		Model:           req.Model,
		ToolChoice:      req.ToolChoice,
		Temperature:     req.Temperature,
		MaxOutputTokens: req.MaxTokens,
		MaxToolCalls:    req.MaxToolCalls,
		Reasoning:       req.Reasoning,
		Provider:        req.Provider,
		Stream:          true,
	}

	for _, t := range req.Tools {
		out.Tools = append(out.Tools, newResponsesTool(t))
	}

	for _, m := range req.Messages {
		items, err := m.responsesItems()
		if err != nil {
			return nil, err
		}

		out.Input = append(out.Input, items...)
	}

	return out, nil
}

func newResponsesTool(t Tool) responsesTool {
	if t.Function == nil {
		return responsesTool{Type: t.Type, Parameters: t.Parameters}
	}

	// /chat/completions sends strict=false to the model when it is left out and
	// /responses does not. Tool definitions sit ahead of the conversation in the
	// prompt, so that difference alone would split the prefix cache in two.
	strict := false

	return responsesTool{
		Type:        t.Type,
		Name:        t.Function.Name,
		Description: t.Function.Description,
		Parameters:  t.Function.Parameters,
		Strict:      &strict,
	}
}

// responsesItems converts one chat message. An assistant message becomes
// several items, because reasoning and tool calls are items of their own.
func (m Message) responsesItems() ([]any, error) {
	if m.Role == "tool" {
		return []any{responsesCallOutput{Type: "function_call_output", CallID: m.ToolCallID, Output: m.responsesContent()}}, nil
	}

	items, err := m.reasoningItems()
	if err != nil {
		return nil, err
	}

	if m.Content != "" || len(m.Images) > 0 || len(m.Files) > 0 {
		items = append(items, responsesMessage{Type: "message", Role: m.Role, Content: m.responsesContent()})
	}

	for _, tc := range m.ToolCalls {
		items = append(items, responsesCall{
			Type:      "function_call",
			CallID:    tc.ID,
			Name:      tc.Function.Name,
			Arguments: tc.Function.Arguments,
		})
	}

	return items, nil
}

func (m Message) responsesContent() any {
	if len(m.Images) == 0 && len(m.Files) == 0 {
		return m.Content
	}

	var parts []responsesPart
	if m.Content != "" {
		parts = append(parts, responsesPart{Type: "input_text", Text: m.Content})
	}

	for _, img := range m.Images {
		parts = append(parts, responsesPart{Type: "input_image", Detail: "auto", ImageURL: img.URL})
	}

	for _, f := range m.Files {
		parts = append(parts, responsesPart{Type: "input_file", Filename: f.Filename, FileData: f.DataURL})
	}

	return parts
}

// reasoningItems converts the reasoning an earlier round of the same turn left
// on m. Encrypted details carry web search and fetch results, which the next
// round needs in order to see them.
func (m Message) reasoningItems() ([]any, error) {
	var details []reasoningDetail
	if raw := reasoningDetailsOrNil(m.ReasoningDetails); raw != nil {
		if err := json.Unmarshal(raw, &details); err != nil {
			return nil, fmt.Errorf("openrouter: decode reasoning details: %w", err)
		}
	}

	var items []any
	hasText := false

	for _, d := range details {
		item := responsesReasoning{Type: "reasoning", ID: d.ID, Summary: []string{}}

		switch d.Type {
		case detailText:
			hasText = true
			item.Content = []responsesPart{{Type: "reasoning_text", Text: d.Text}}
		case detailEncrypted:
			item.EncryptedContent = d.Data
		default:
			continue
		}

		items = append(items, item)
	}

	// Some /chat/completions responses carry the text only in the plain field.
	if m.Reasoning != "" && !hasText {
		text := responsesReasoning{
			Type:    "reasoning",
			Summary: []string{},
			Content: []responsesPart{{Type: "reasoning_text", Text: m.Reasoning}},
		}
		items = append([]any{text}, items...)
	}

	return items, nil
}

// The response side: server-sent events, then one final response.

type responsesEvent struct {
	Type     string           `json:"type"`
	Delta    string           `json:"delta"`
	Item     responsesOutput  `json:"item"`
	Response *responsesResult `json:"response"`
	Message  string           `json:"message"` // set on error events
}

type responsesOutput struct {
	Type             string          `json:"type"`
	ID               string          `json:"id"`
	Content          json.RawMessage `json:"content"` // parts, or a string on a fetched page
	EncryptedContent string          `json:"encrypted_content"`
	CallID           string          `json:"call_id"`
	Name             string          `json:"name"`
	Arguments        string          `json:"arguments"`
	URL              string          `json:"url"`
	Action           struct {
		Query string `json:"query"`
	} `json:"action"`
}

type responsesResult struct {
	ID                string            `json:"id"`
	Model             string            `json:"model"`
	Output            []responsesOutput `json:"output"`
	Error             *APIError         `json:"error"`
	IncompleteDetails struct {
		Reason string `json:"reason"`
	} `json:"incomplete_details"`
	Usage struct {
		InputTokens         int                     `json:"input_tokens"`
		InputTokensDetails  PromptTokensDetails     `json:"input_tokens_details"`
		OutputTokens        int                     `json:"output_tokens"`
		OutputTokensDetails CompletionTokensDetails `json:"output_tokens_details"`
		TotalTokens         int                     `json:"total_tokens"`
		Cost                float64                 `json:"cost"`
	} `json:"usage"`
}

// readResponsesStream reports events until the final one, which carries the
// complete response. A stream that ends any other way is an error, so a partial
// answer is never mistaken for a whole one.
func readResponsesStream(body io.Reader, onEvent func(StreamEvent)) (*responsesResult, error) {
	lines := bufio.NewScanner(body)
	lines.Buffer(make([]byte, 0, 64<<10), maxStreamLineBytes)

	for lines.Scan() {
		// Blank separators and keep-alive comments carry no data.
		data, ok := bytes.CutPrefix(lines.Bytes(), []byte("data:"))
		if !ok || string(bytes.TrimSpace(data)) == "[DONE]" {
			continue
		}

		var ev responsesEvent
		if err := json.Unmarshal(data, &ev); err != nil {
			return nil, fmt.Errorf("openrouter: decode stream event: %w", err)
		}

		if ev.final() {
			return ev.result()
		}

		if out := ev.progress(); out != (StreamEvent{}) && onEvent != nil {
			onEvent(out)
		}
	}

	if err := lines.Err(); err != nil {
		return nil, fmt.Errorf("openrouter: read stream: %w", err)
	}

	return nil, errors.New("openrouter: stream ended before the response was complete")
}

// final reports whether ev ends the stream, successfully or not.
func (ev responsesEvent) final() bool {
	switch ev.Type {
	case "response.completed", "response.failed", "response.incomplete", "error":
		return true
	default:
		return false
	}
}

// result is the complete response a final event carries, or why there is none.
func (ev responsesEvent) result() (*responsesResult, error) {
	if ev.Response == nil {
		return nil, fmt.Errorf("openrouter: %s: %s", ev.Type, ev.Message)
	}

	if ev.Response.Error != nil {
		return nil, errors.New(formatAPIError(ev.Response.Error))
	}

	if ev.Type != "response.completed" {
		return nil, fmt.Errorf("openrouter: %s: %s", ev.Type, ev.Response.IncompleteDetails.Reason)
	}

	return ev.Response, nil
}

// progress is what a watcher learns from ev; the zero value means nothing.
func (ev responsesEvent) progress() StreamEvent {
	switch ev.Type {
	case "response.reasoning_text.delta":
		return StreamEvent{Reasoning: ev.Delta}
	case "response.reasoning_text.done":
		// Separates this block from the next one, which may follow a tool call.
		return StreamEvent{Reasoning: "\n"}
	case "response.output_item.done":
		switch ev.Item.Type {
		case "openrouter:web_search":
			return StreamEvent{SearchQuery: ev.Item.Action.Query}
		case "openrouter:web_fetch":
			return StreamEvent{PageURL: ev.Item.URL}
		}
	}

	return StreamEvent{}
}

// chatResponse folds the output items into the single assistant message that
// /chat/completions returns for the same generation.
func (r *responsesResult) chatResponse() (*ChatCompletionResponse, error) {
	msg := Message{Role: "assistant"}
	finish := "stop"

	var details []reasoningDetail

	for _, item := range r.Output {
		switch item.Type {
		case "message":
			text, err := item.text()
			if err != nil {
				return nil, err
			}

			msg.Content += text
		case "reasoning":
			detail, err := item.reasoningDetail()
			if err != nil {
				return nil, err
			}

			msg.Reasoning += detail.Text
			details = append(details, detail)
		case "function_call":
			finish = "tool_calls"
			msg.ToolCalls = append(msg.ToolCalls, ToolCall{
				ID:       item.CallID,
				Type:     "function",
				Function: FunctionCall{Name: item.Name, Arguments: item.Arguments},
			})
		}
	}

	if len(details) > 0 {
		raw, err := json.Marshal(details)
		if err != nil {
			return nil, fmt.Errorf("openrouter: encode reasoning details: %w", err)
		}

		msg.ReasoningDetails = raw
	}

	return &ChatCompletionResponse{
		ID:      r.ID,
		Model:   r.Model,
		Choices: []Choice{{Message: msg, FinishReason: finish}},
		Usage: &Usage{
			PromptTokens:            r.Usage.InputTokens,
			CompletionTokens:        r.Usage.OutputTokens,
			TotalTokens:             r.Usage.TotalTokens,
			Cost:                    r.Usage.Cost,
			PromptTokensDetails:     r.Usage.InputTokensDetails,
			CompletionTokensDetails: r.Usage.OutputTokensDetails,
		},
	}, nil
}

func (o responsesOutput) reasoningDetail() (reasoningDetail, error) {
	if o.EncryptedContent != "" {
		return reasoningDetail{Type: detailEncrypted, ID: o.ID, Data: o.EncryptedContent}, nil
	}

	text, err := o.text()

	return reasoningDetail{Type: detailText, Text: text}, err
}

// text joins the text parts of a message or reasoning item.
func (o responsesOutput) text() (string, error) {
	if len(o.Content) == 0 {
		return "", nil
	}

	var parts []responsesPart
	if err := json.Unmarshal(o.Content, &parts); err != nil {
		return "", fmt.Errorf("openrouter: decode %s content: %w", o.Type, err)
	}

	var b strings.Builder
	for _, p := range parts {
		b.WriteString(p.Text)
	}

	return b.String(), nil
}
