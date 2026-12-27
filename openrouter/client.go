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
	"unicode/utf8"
)

const (
	// DefaultBaseURL is the OpenRouter API origin (path /chat/completions is appended).
	DefaultBaseURL = "https://openrouter.ai/api/v1"

	maxRateLimitRetries = 5
	maxBackoffSeconds   = 30
	maxResponseBytes    = 16 << 20
)

var defaultHTTPClient = &http.Client{Timeout: 3 * time.Minute}

// Client calls OpenRouter's OpenAI-compatible chat API.
type Client struct {
	APIKey string

	// BaseURL is the API prefix without trailing slash, e.g. https://openrouter.ai/api/v1
	BaseURL string

	// HTTPClient overrides the transport used for requests; when nil, a shared
	// client with a 3-minute timeout (defaultHTTPClient) is used so hung
	// upstream connections never block a chat forever.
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
	if err := c.validateChatReq(req); err != nil {
		return nil, err
	}
	var lastErr error
	for attempt := range maxRateLimitRetries {
		if err := sleepBackoff(ctx, attempt); err != nil {
			return nil, err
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

func (c *Client) validateChatReq(req *ChatCompletionRequest) error {
	if c.APIKey == "" {
		return fmt.Errorf("openrouter: APIKey is required")
	}
	if req == nil || req.Model == "" {
		return fmt.Errorf("openrouter: Model is required")
	}
	if len(req.Messages) == 0 {
		return fmt.Errorf("openrouter: at least one message is required")
	}
	return nil
}

func sleepBackoff(ctx context.Context, attempt int) error {
	if attempt == 0 {
		return nil
	}
	sec := min(1<<uint(attempt-1), maxBackoffSeconds)
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-time.After(time.Duration(sec) * time.Second):
		return nil
	}
}

func (c *Client) postJSON(ctx context.Context, path string, payload any) (int, []byte, error) {
	resp, err := c.post(ctx, path, payload)
	if err != nil {
		return 0, nil, err
	}
	defer func() { _ = resp.Body.Close() }()

	raw, err := io.ReadAll(io.LimitReader(resp.Body, maxResponseBytes))
	return resp.StatusCode, raw, err
}

// post sends payload as JSON and returns the open response; the caller closes it.
func (c *Client) post(ctx context.Context, path string, payload any) (*http.Response, error) {
	body, err := json.Marshal(payload)
	if err != nil {
		return nil, fmt.Errorf("openrouter: encode request: %w", err)
	}
	base := c.BaseURL
	if base == "" {
		base = DefaultBaseURL
	}
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, strings.TrimSuffix(base, "/")+path, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	c.setHeaders(httpReq)

	client := c.HTTPClient
	if client == nil {
		client = defaultHTTPClient
	}
	return client.Do(httpReq)
}

func (c *Client) setHeaders(req *http.Request) {
	req.Header.Set("Authorization", "Bearer "+c.APIKey)
	req.Header.Set("Content-Type", "application/json")
	if c.AppReferer != "" {
		req.Header.Set("HTTP-Referer", c.AppReferer)
	}
	if c.AppTitle != "" {
		req.Header.Set("X-Title", c.AppTitle)
		req.Header.Set("X-OpenRouter-Title", c.AppTitle)
	}
}

// chatCompletionOnce performs one POST /chat/completions attempt and classifies
// whether the failure is transient/retryable. OpenRouter can surface upstream
// rate limits either as HTTP 429 or inside a JSON error body with HTTP 200, so
// both the status code and the decoded APIError.Code are inspected.
func (c *Client) chatCompletionOnce(ctx context.Context, req *ChatCompletionRequest) (*ChatCompletionResponse, bool, error) {
	status, raw, err := c.postJSON(ctx, "/chat/completions", req)
	if err != nil {
		return nil, false, err
	}
	if isTransientHTTP(status) {
		return nil, true, fmt.Errorf("HTTP %d: %s", status, truncateBody(raw))
	}
	var out ChatCompletionResponse
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, false, fmt.Errorf("openrouter: decode response: %w (body: %s)", err, truncateBody(raw))
	}
	retryable := isRateLimitHTTP(status, out.Error)
	if out.Error != nil {
		return &out, retryable, fmt.Errorf("%s", formatAPIError(out.Error))
	}
	if status < 200 || status >= 300 {
		return &out, retryable, fmt.Errorf("HTTP %d: %s", status, truncateBody(raw))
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

// Transcribe sends audio to OpenRouter's speech-to-text endpoint, retrying on
// transient 429/5xx responses. format is a file type such as ogg.
func (c *Client) Transcribe(ctx context.Context, audio []byte, format string) (string, error) {
	format, err := c.validateTranscribeReq(audio, format)
	if err != nil {
		return "", err
	}
	payload := transcriptionRequest{
		Model: WhisperTurbo,
		InputAudio: inputAudioIn{
			Data:   base64.StdEncoding.EncodeToString(audio),
			Format: format,
		},
	}
	var lastErr error
	for attempt := range maxRateLimitRetries {
		if err := sleepBackoff(ctx, attempt); err != nil {
			return "", err
		}
		text, retryable, err := c.transcribeOnce(ctx, payload)
		if err == nil {
			return text, nil
		}
		lastErr = err
		if !retryable {
			return "", err
		}
	}
	return "", lastErr
}

// transcribeOnce performs one POST /audio/transcriptions attempt. Like chat
// completions, OpenRouter can report upstream 429 rate limits inside a JSON
// error body even when the HTTP status is 200, so both are treated as retryable.
func (c *Client) transcribeOnce(ctx context.Context, payload transcriptionRequest) (string, bool, error) {
	status, raw, err := c.postJSON(ctx, "/audio/transcriptions", payload)
	if err != nil {
		return "", false, err
	}
	if isTransientHTTP(status) || status == 429 {
		return "", true, fmt.Errorf("HTTP %d: %s", status, truncateBody(raw))
	}
	return decodeTranscription(status, raw)
}

func isTransientHTTP(status int) bool {
	return status == 502 || status == 503 || status == 504
}

func (c *Client) validateTranscribeReq(audio []byte, format string) (string, error) {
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
	return format, nil
}

func decodeTranscription(status int, raw []byte) (string, bool, error) {
	var out transcriptionResponse
	if err := json.Unmarshal(raw, &out); err != nil {
		return "", false, fmt.Errorf("openrouter: decode transcription: %w (body: %s)", err, truncateBody(raw))
	}
	retryable := isRateLimitHTTP(status, out.Error)
	if out.Error != nil {
		return "", retryable, fmt.Errorf("%s", formatAPIError(out.Error))
	}
	if status < 200 || status >= 300 {
		return "", retryable, fmt.Errorf("HTTP %d: %s", status, truncateBody(raw))
	}
	text := strings.TrimSpace(out.Text)
	if text == "" {
		return "", false, fmt.Errorf("openrouter: empty transcription")
	}
	return text, false, nil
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
	return trimUTF8String(string(b), maxLen) + "…"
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
			meta = trimUTF8String(meta, maxMeta) + "…"
		}
		msg += " metadata=" + meta
	}
	return msg
}

func trimUTF8String(s string, maxBytes int) string {
	if len(s) <= maxBytes {
		return s
	}
	cut := maxBytes
	for cut > 0 && !utf8.RuneStart(s[cut]) {
		cut--
	}
	return s[:cut]
}
