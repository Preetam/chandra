package openrouter

import (
	"encoding/json"
	"fmt"
	"strings"
)

// ChatCompletionRequest is the body for POST /chat/completions.
// See: https://openrouter.ai/docs/api/api-reference/chat/send-chat-completion-request
type ChatCompletionRequest struct {
	Model        string           `json:"model"`
	Messages     []Message        `json:"messages"`
	Tools        []Tool           `json:"tools,omitempty"`
	ToolChoice   any              `json:"tool_choice,omitempty"` // "auto", "none", or object
	Temperature  *float64         `json:"temperature,omitempty"`
	MaxTokens    *int             `json:"max_tokens,omitempty"`
	MaxToolCalls *int             `json:"max_tool_calls,omitempty"`
	Stream       bool             `json:"stream,omitempty"`
	Reasoning    *ReasoningConfig `json:"reasoning,omitempty"`
	Provider     *ProviderConfig  `json:"provider,omitempty"`
}

// ProviderConfig controls OpenRouter upstream provider selection so consecutive
// turns stay sticky to one provider and preserve prompt prefix caching.
type ProviderConfig struct {
	Order          []string `json:"order,omitempty"`
	AllowFallbacks *bool    `json:"allow_fallbacks,omitempty"`
}

// ReasoningConfig turns on a model's thinking pass. The thoughts are not shown to the user.
type ReasoningConfig struct {
	Enabled bool   `json:"enabled"`
	Effort  string `json:"effort,omitempty"`
}

// Message is one chat message (system, user, assistant, or tool).
// Content is text. Images, when set, are sent with that text as a content array.
type Message struct {
	Role             string          `json:"role"`
	Content          string          `json:"content,omitempty"`
	Images           []ImageInput    `json:"-"`
	Files            []FileInput     `json:"-"`
	Name             string          `json:"name,omitempty"`
	ToolCalls        []ToolCall      `json:"tool_calls,omitempty"`
	ToolCallID       string          `json:"tool_call_id,omitempty"`
	Reasoning        string          `json:"reasoning,omitempty"`
	ReasoningDetails json.RawMessage `json:"reasoning_details,omitempty"`
}

// ImageInput is one image attached to a message. URL is an https URL or a data URL.
type ImageInput struct {
	URL string
}

// FileInput is a PDF attached to a message. DataURL is a data:application/pdf URL.
type FileInput struct {
	Filename string
	DataURL  string
}

type contentPart struct {
	Type     string    `json:"type"`
	Text     string    `json:"text,omitempty"`
	ImageURL *imageURL `json:"image_url,omitempty"`
	File     *filePart `json:"file,omitempty"`
}

type imageURL struct {
	URL string `json:"url"`
}

type filePart struct {
	Filename string `json:"filename"`
	FileData string `json:"file_data"`
}

// MarshalJSON sends Content as a string, or as text plus image parts when Images is set.
func (m Message) MarshalJSON() ([]byte, error) {
	payload := struct {
		Role             string          `json:"role"`
		Content          any             `json:"content,omitempty"`
		Name             string          `json:"name,omitempty"`
		ToolCalls        []ToolCall      `json:"tool_calls,omitempty"`
		ToolCallID       string          `json:"tool_call_id,omitempty"`
		Reasoning        string          `json:"reasoning,omitempty"`
		ReasoningDetails json.RawMessage `json:"reasoning_details,omitempty"`
	}{
		Role:             m.Role,
		Name:             m.Name,
		ToolCalls:        m.ToolCalls,
		ToolCallID:       m.ToolCallID,
		Reasoning:        m.Reasoning,
		ReasoningDetails: reasoningDetailsOrNil(m.ReasoningDetails),
	}
	if len(m.Images) > 0 || len(m.Files) > 0 {
		parts := make([]contentPart, 0, 1+len(m.Images)+len(m.Files))
		if m.Content != "" {
			parts = append(parts, contentPart{Type: "text", Text: m.Content})
		}
		for _, img := range m.Images {
			parts = append(parts, contentPart{Type: "image_url", ImageURL: &imageURL{URL: img.URL}})
		}
		for _, f := range m.Files {
			parts = append(parts, contentPart{Type: "file", File: &filePart{Filename: f.Filename, FileData: f.DataURL}})
		}
		payload.Content = parts
	} else if m.Content != "" {
		payload.Content = m.Content
	}
	return json.Marshal(payload)
}

func reasoningDetailsOrNil(raw json.RawMessage) json.RawMessage {
	if len(raw) == 0 || string(raw) == "null" {
		return nil
	}
	return raw
}

// UnmarshalJSON accepts content as a string, null, or a list of text and image parts.
func (m *Message) UnmarshalJSON(b []byte) error {
	var wire struct {
		Role             string          `json:"role"`
		Content          json.RawMessage `json:"content"`
		Name             string          `json:"name"`
		ToolCalls        []ToolCall      `json:"tool_calls"`
		ToolCallID       string          `json:"tool_call_id"`
		Reasoning        string          `json:"reasoning"`
		ReasoningDetails json.RawMessage `json:"reasoning_details"`
	}
	if err := json.Unmarshal(b, &wire); err != nil {
		return err
	}
	m.Role = wire.Role
	m.Name = wire.Name
	m.ToolCalls = wire.ToolCalls
	m.ToolCallID = wire.ToolCallID
	m.Reasoning = wire.Reasoning
	m.ReasoningDetails = reasoningDetailsOrNil(wire.ReasoningDetails)
	m.Content = ""
	m.Images = nil
	m.Files = nil
	if len(wire.Content) == 0 || string(wire.Content) == "null" {
		return nil
	}
	switch wire.Content[0] {
	case '"':
		return json.Unmarshal(wire.Content, &m.Content)
	case '[':
		return m.unmarshalContentParts(wire.Content)
	default:
		return fmt.Errorf("openrouter: unsupported message content")
	}
}

func (m *Message) unmarshalContentParts(raw json.RawMessage) error {
	var parts []contentPart
	if err := json.Unmarshal(raw, &parts); err != nil {
		return err
	}
	var texts []string
	for _, p := range parts {
		m.appendContentPart(p, &texts)
	}
	m.Content = strings.Join(texts, "\n")
	return nil
}

func (m *Message) appendContentPart(p contentPart, texts *[]string) {
	switch p.Type {
	case "text":
		if p.Text != "" {
			*texts = append(*texts, p.Text)
		}
	case "image_url":
		if p.ImageURL != nil && p.ImageURL.URL != "" {
			m.Images = append(m.Images, ImageInput{URL: p.ImageURL.URL})
		}
	case "file":
		if p.File != nil && p.File.FileData != "" {
			m.Files = append(m.Files, FileInput{Filename: p.File.Filename, DataURL: p.File.FileData})
		}
	}
}

// FunctionCall is the function name + JSON arguments inside a ToolCall.
type FunctionCall struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

// ToolCall is an assistant message tool invocation (OpenAI-compatible).
type ToolCall struct {
	ID       string       `json:"id"`
	Type     string       `json:"type"`
	Function FunctionCall `json:"function"`
}

// Tool is a function the model may call, or an OpenRouter server tool such as web search.
type Tool struct {
	Type       string         `json:"type"`
	Function   *ToolFunction  `json:"function,omitempty"`
	Parameters map[string]any `json:"parameters,omitempty"`
}

// ToolFunction describes a single callable function.
type ToolFunction struct {
	Name        string `json:"name"`
	Description string `json:"description,omitempty"`
	Parameters  any    `json:"parameters,omitempty"` // JSON Schema object
}

// ChatCompletionResponse is a non-streaming completion response.
type ChatCompletionResponse struct {
	ID       string    `json:"id"`
	Model    string    `json:"model"`
	Provider string    `json:"provider,omitempty"`
	Choices  []Choice  `json:"choices"`
	Usage    *Usage    `json:"usage,omitempty"`
	Error    *APIError `json:"error,omitempty"`
}

// Choice is one completion alternative.
type Choice struct {
	Index        int     `json:"index"`
	Message      Message `json:"message"`
	FinishReason string  `json:"finish_reason,omitempty"`
}

// Usage reports token counts, cache hits, reasoning tokens, and USD cost.
type Usage struct {
	PromptTokens            int                     `json:"prompt_tokens"`
	CompletionTokens        int                     `json:"completion_tokens"`
	TotalTokens             int                     `json:"total_tokens"`
	Cost                    float64                 `json:"cost,omitempty"`
	PromptTokensDetails     PromptTokensDetails     `json:"prompt_tokens_details,omitempty"`
	CompletionTokensDetails CompletionTokensDetails `json:"completion_tokens_details,omitempty"`
}

// PromptTokensDetails breaks down prompt tokens by cache hit/write.
type PromptTokensDetails struct {
	CachedTokens     int `json:"cached_tokens,omitempty"`
	CacheWriteTokens int `json:"cache_write_tokens,omitempty"`
}

// CompletionTokensDetails breaks down completion tokens by reasoning usage.
type CompletionTokensDetails struct {
	ReasoningTokens int `json:"reasoning_tokens,omitempty"`
}

// APIError is returned in the JSON body on some failures.
// See https://openrouter.ai/docs/api/reference/errors — provider failures often
// include extra detail in Metadata (e.g. provider_name, raw).
type APIError struct {
	Message  string          `json:"message"`
	Type     string          `json:"type,omitempty"`
	Code     any             `json:"code,omitempty"`
	Metadata json.RawMessage `json:"metadata,omitempty"`
}
