package openrouter

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

const (
	// DefaultBaseURL is the OpenRouter API origin (path /chat/completions is appended).
	DefaultBaseURL = "https://openrouter.ai/api/v1"

	maxRateLimitRetries = 5
	maxBackoffSeconds   = 30
)

// Client calls OpenRouter's OpenAI-compatible chat API.
type Client struct {
	APIKey string

	// BaseURL is the API prefix without trailing slash, e.g. https://openrouter.ai/api/v1
	BaseURL string

	// HTTPClient is used for requests; http.DefaultClient if nil.
	HTTPClient *http.Client

	// AppReferer is sent as HTTP-Referer (optional; OpenRouter recommends for rankings).
	AppReferer string

	// AppTitle is sent as X-Title (optional).
	AppTitle string
}

// ChatCompletion sends a chat completion request and parses the JSON response.
// It retries on HTTP 429 and on JSON error bodies with code 429 (free-tier upstream
// rate limits), with exponential backoff up to maxBackoffSeconds.
func (c *Client) ChatCompletion(ctx context.Context, req *ChatCompletionRequest) (*ChatCompletionResponse, error) {
	if c.APIKey == "" {
		return nil, fmt.Errorf("openrouter: APIKey is required")
	}
	if req == nil || req.Model == "" {
		return nil, fmt.Errorf("openrouter: Model is required")
	}
	if len(req.Messages) == 0 {
		return nil, fmt.Errorf("openrouter: at least one message is required")
	}

	var lastErr error
	for attempt := 0; attempt < maxRateLimitRetries; attempt++ {
		if attempt > 0 {
			sec := 1 << uint(attempt-1)
			if sec > maxBackoffSeconds {
				sec = maxBackoffSeconds
			}
			d := time.Duration(sec) * time.Second
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			case <-time.After(d):
			}
		}

		out, rateLimited, err := c.chatCompletionOnce(ctx, req)
		if err == nil {
			return out, nil
		}
		lastErr = err
		if !rateLimited {
			return nil, err
		}
	}
	return nil, lastErr
}

func (c *Client) chatCompletionOnce(ctx context.Context, req *ChatCompletionRequest) (*ChatCompletionResponse, bool, error) {
	base := c.BaseURL
	if base == "" {
		base = DefaultBaseURL
	}
	base = strings.TrimSuffix(base, "/")

	body, err := json.Marshal(req)
	if err != nil {
		return nil, false, fmt.Errorf("openrouter: encode request: %w", err)
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, base+"/chat/completions", bytes.NewReader(body))
	if err != nil {
		return nil, false, err
	}
	httpReq.Header.Set("Authorization", "Bearer "+c.APIKey)
	httpReq.Header.Set("Content-Type", "application/json")
	if c.AppReferer != "" {
		httpReq.Header.Set("HTTP-Referer", c.AppReferer)
	}
	if c.AppTitle != "" {
		httpReq.Header.Set("X-Title", c.AppTitle)
		httpReq.Header.Set("X-OpenRouter-Title", c.AppTitle)
	}

	client := c.HTTPClient
	if client == nil {
		client = http.DefaultClient
	}
	resp, err := client.Do(httpReq)
	if err != nil {
		return nil, false, err
	}
	defer func() { _ = resp.Body.Close() }()

	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, false, err
	}

	var out ChatCompletionResponse
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, false, fmt.Errorf("openrouter: decode response: %w (body: %s)", err, truncateBody(raw))
	}

	rateLimited := isRateLimitHTTP(resp.StatusCode, out.Error)

	if out.Error != nil {
		return &out, rateLimited, fmt.Errorf("%s", formatAPIError(out.Error))
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return &out, rateLimited, fmt.Errorf("HTTP %d: %s", resp.StatusCode, truncateBody(raw))
	}
	if len(out.Choices) == 0 {
		return &out, false, fmt.Errorf("empty choices (body: %s)", truncateBody(raw))
	}
	return &out, false, nil
}

// WhisperTurbo is the speech-to-text model used for voice notes.
const WhisperTurbo = "openai/whisper-large-v3-turbo"

type transcriptionRequest struct {
	Model      string       `json:"model"`
	InputAudio inputAudioIn `json:"input_audio"`
}

type inputAudioIn struct {
	Data   string `json:"data"`
	Format string `json:"format"`
}

type transcriptionResponse struct {
	Text  string    `json:"text"`
	Error *APIError `json:"error,omitempty"`
}

// Transcribe sends audio to OpenRouter's speech-to-text endpoint.
// format is a file type such as ogg. Language is left unset so the model can detect it.
func (c *Client) Transcribe(ctx context.Context, audio []byte, format string) (string, error) {
	if c.APIKey == "" {
		return "", fmt.Errorf("openrouter: APIKey is required")
	}
	if len(audio) == 0 {
		return "", fmt.Errorf("openrouter: audio is empty")
	}
	format = strings.TrimSpace(strings.ToLower(format))
	if format == "" {
		return "", fmt.Errorf("openrouter: audio format is required")
	}

	base := c.BaseURL
	if base == "" {
		base = DefaultBaseURL
	}
	base = strings.TrimSuffix(base, "/")

	body, err := json.Marshal(transcriptionRequest{
		Model: WhisperTurbo,
		InputAudio: inputAudioIn{
			Data:   base64.StdEncoding.EncodeToString(audio),
			Format: format,
		},
	})
	if err != nil {
		return "", fmt.Errorf("openrouter: encode transcription: %w", err)
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, base+"/audio/transcriptions", bytes.NewReader(body))
	if err != nil {
		return "", err
	}
	httpReq.Header.Set("Authorization", "Bearer "+c.APIKey)
	httpReq.Header.Set("Content-Type", "application/json")
	if c.AppReferer != "" {
		httpReq.Header.Set("HTTP-Referer", c.AppReferer)
	}
	if c.AppTitle != "" {
		httpReq.Header.Set("X-Title", c.AppTitle)
		httpReq.Header.Set("X-OpenRouter-Title", c.AppTitle)
	}

	client := c.HTTPClient
	if client == nil {
		client = http.DefaultClient
	}
	resp, err := client.Do(httpReq)
	if err != nil {
		return "", err
	}
	defer func() { _ = resp.Body.Close() }()

	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", err
	}
	var out transcriptionResponse
	if err := json.Unmarshal(raw, &out); err != nil {
		return "", fmt.Errorf("openrouter: decode transcription: %w (body: %s)", err, truncateBody(raw))
	}
	if out.Error != nil {
		return "", fmt.Errorf("%s", formatAPIError(out.Error))
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return "", fmt.Errorf("HTTP %d: %s", resp.StatusCode, truncateBody(raw))
	}
	text := strings.TrimSpace(out.Text)
	if text == "" {
		return "", fmt.Errorf("openrouter: empty transcription")
	}
	return text, nil
}

func isRateLimitHTTP(status int, apiErr *APIError) bool {
	if status == 429 {
		return true
	}
	if apiErr == nil {
		return false
	}
	return is429Code(apiErr.Code)
}

func is429Code(code any) bool {
	switch v := code.(type) {
	case float64:
		return int(v) == 429
	case int:
		return v == 429
	case int64:
		return v == 429
	case json.Number:
		n, err := v.Int64()
		return err == nil && n == 429
	case string:
		return v == "429"
	default:
		return false
	}
}

func truncateBody(b []byte) string {
	const maxLen = 512
	if len(b) <= maxLen {
		return string(b)
	}
	return string(b[:maxLen]) + "…"
}

func formatAPIError(e *APIError) string {
	if e == nil {
		return ""
	}
	msg := e.Message
	if msg == "" {
		msg = "unknown API error"
	}
	if e.Type != "" {
		msg += " (type=" + e.Type + ")"
	}
	if e.Code != nil {
		msg += fmt.Sprintf(" code=%v", e.Code)
	}
	if len(e.Metadata) > 0 {
		const maxMeta = 2048
		meta := string(e.Metadata)
		if len(meta) > maxMeta {
			meta = meta[:maxMeta] + "…"
		}
		msg += " metadata=" + meta
	}
	return msg
}
