// Package telegram implements a minimal Telegram Bot API client, message
// markup formatter, and inbound attachment classifier.
package telegram

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

const (
	// MaxMessageLen is Telegram's hard byte/char limit for one message.
	MaxMessageLen = 4096
	// SplitLen is the target chunk size when splitting long replies.
	SplitLen = 4000
	// TypingRefreshInterval keeps the "typing..." indicator alive during slow turns.
	TypingRefreshInterval = 4 * time.Second
)

// Messenger is the narrow Telegram interface used by the application loop.
// Tests substitute a testify/mock implementation.
type Messenger interface {
	SendMessage(chatID int64, text string) error
	SendReply(chatID int64, text string, replyTo int) error
	SendChatAction(chatID int64, action string) error
	SendPhoto(chatID int64, path string) error
	SendDocument(chatID int64, path string) error
	DownloadFile(ctx context.Context, fileID, dest string, maxBytes int64) error
}

// Bot talks to the Telegram Bot API over HTTPS.
type Bot struct {
	Token string
	// BaseURL overrides the API origin in tests. Empty uses https://api.telegram.org.
	BaseURL string
}

var httpClient = &http.Client{Timeout: 45 * time.Second}

type boolResponse struct {
	OK          bool   `json:"ok"`
	Description string `json:"description,omitempty"`
}

type updatesResponse struct {
	OK     bool     `json:"ok"`
	Result []Update `json:"result"`
}

type getFileResponse struct {
	OK          bool   `json:"ok"`
	Description string `json:"description,omitempty"`
	Result      struct {
		FilePath string `json:"file_path"`
		FileSize int64  `json:"file_size"`
	} `json:"result"`
}

// GetUpdates long-polls Telegram for updates starting at offset.
func (b *Bot) GetUpdates(ctx context.Context, offset int64) ([]Update, error) {
	u := fmt.Sprintf("%s?offset=%d&timeout=30", b.methodURL("getUpdates"), offset)
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return nil, b.redactErr("getUpdates", err)
	}
	resp, err := httpClient.Do(req)
	if err != nil {
		return nil, b.ctxOrRedact(ctx, "getUpdates", err)
	}
	defer func() { _ = resp.Body.Close() }()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, b.redactErr("getUpdates read", err)
	}
	var tr updatesResponse
	if err := json.Unmarshal(body, &tr); err != nil {
		return nil, b.redactErr("getUpdates parse", err)
	}
	if !tr.OK {
		return nil, b.redactErr("getUpdates", fmt.Errorf("telegram error: %s", string(body)))
	}
	return tr.Result, nil
}

// SendMessage sends text to chatID, splitting long messages into chunks.
func (b *Bot) SendMessage(chatID int64, text string) error {
	return b.sendText(chatID, text, 0)
}

// SendReply quotes replyTo on the first chunk. If Telegram rejects the quote
// target (e.g. deleted message), it falls back to a normal message.
func (b *Bot) SendReply(chatID int64, text string, replyTo int) error {
	return b.sendText(chatID, text, replyTo)
}

// SendPhoto uploads path as a Telegram photo.
func (b *Bot) SendPhoto(chatID int64, path string) error {
	return b.sendMultipart("sendPhoto", "photo", chatID, path)
}

// SendDocument uploads path as a Telegram document.
func (b *Bot) SendDocument(chatID int64, path string) error {
	return b.sendMultipart("sendDocument", "document", chatID, path)
}

// SendThinkingDraft shows or updates a draft in a private chat: a preview that
// disappears on its own after about 30 seconds or when the bot sends a message.
// html is rich-message HTML, the only kind that may use <tg-thinking>.
func (b *Bot) SendThinkingDraft(chatID int64, draftID int, html string) error {
	return b.postJSON("sendRichMessageDraft", map[string]any{
		"chat_id": chatID, "draft_id": draftID, "rich_message": map[string]any{"html": html},
	})
}

// SendEphemeral sends a rich-HTML group message that only userID and the bot can
// see, and returns the id needed to edit or delete it. Telegram allows this only
// where the bot is a group administrator.
func (b *Bot) SendEphemeral(chatID, userID int64, html string) (int, error) {
	var msg struct {
		EphemeralMessageID int `json:"ephemeral_message_id"`
	}

	err := b.call("sendRichMessage", map[string]any{
		"chat_id":                      chatID,
		"rich_message":                 map[string]any{"html": html},
		"ephemeral_message_parameters": map[string]any{"receiver_user_id": userID},
	}, &msg)
	if err != nil {
		return 0, err
	}

	// Without the id the message could never be edited or removed.
	if msg.EphemeralMessageID == 0 {
		return 0, errors.New("sendRichMessage: no ephemeral_message_id in the result")
	}

	return msg.EphemeralMessageID, nil
}

// EditEphemeral replaces the rich HTML of an ephemeral message.
func (b *Bot) EditEphemeral(chatID, userID int64, ephemeralID int, html string) error {
	return b.postJSON("editEphemeralMessageText", map[string]any{
		"chat_id": chatID, "receiver_user_id": userID, "ephemeral_message_id": ephemeralID,
		"rich_message": map[string]any{"html": html},
	})
}

// DeleteEphemeral removes an ephemeral message.
func (b *Bot) DeleteEphemeral(chatID, userID int64, ephemeralID int) error {
	return b.postJSON("deleteEphemeralMessage", map[string]any{
		"chat_id": chatID, "receiver_user_id": userID, "ephemeral_message_id": ephemeralID,
	})
}

// SendChatAction sends a chat action such as "typing".
func (b *Bot) SendChatAction(chatID int64, action string) error {
	return b.postJSON("sendChatAction", map[string]any{"chat_id": chatID, "action": action})
}

// DownloadFile resolves fileID via getFile and streams the file into dest,
// rejecting downloads larger than maxBytes when maxBytes > 0.
func (b *Bot) DownloadFile(ctx context.Context, fileID, dest string, maxBytes int64) error {
	if fileID == "" {
		return errors.New("download: missing file id")
	}
	filePath, err := b.resolveFilePath(ctx, fileID, maxBytes)
	if err != nil {
		return err
	}
	return b.streamFile(ctx, filePath, dest, maxBytes)
}

func (b *Bot) resolveFilePath(ctx context.Context, fileID string, maxBytes int64) (string, error) {
	u := fmt.Sprintf("%s?file_id=%s", b.methodURL("getFile"), url.QueryEscape(fileID))
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return "", b.redactErr("getFile", err)
	}
	resp, err := httpClient.Do(req)
	if err != nil {
		return "", b.ctxOrRedact(ctx, "getFile", err)
	}
	defer func() { _ = resp.Body.Close() }()

	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", b.redactErr("getFile read", err)
	}
	var gf getFileResponse
	if err := json.Unmarshal(raw, &gf); err != nil {
		return "", b.redactErr("getFile parse", err)
	}
	if !gf.OK || gf.Result.FilePath == "" {
		return "", b.redactErr("getFile", errors.New(gf.Description))
	}
	if maxBytes > 0 && gf.Result.FileSize > maxBytes {
		return "", errors.New("file is too large")
	}
	return gf.Result.FilePath, nil
}

func (b *Bot) streamFile(ctx context.Context, filePath, dest string, maxBytes int64) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, b.fileURL(filePath), nil)
	if err != nil {
		return b.redactErr("download", err)
	}
	resp, err := httpClient.Do(req)
	if err != nil {
		return b.ctxOrRedact(ctx, "download", err)
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode != http.StatusOK {
		return b.redactErr("download", fmt.Errorf("HTTP %d", resp.StatusCode))
	}
	return writeBoundedFile(dest, resp.Body, maxBytes, func(err error) error {
		return b.redactErr("download", err)
	})
}

// writeBoundedFile streams r into dest while enforcing maxBytes. The file is
// closed explicitly before any error removal so the descriptor is never held
// open across unlink, and Close errors are surfaced rather than swallowed.
func writeBoundedFile(dest string, r io.Reader, maxBytes int64, wrapErr func(error) error) error {
	f, err := os.OpenFile(dest, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o600)
	if err != nil {
		return err
	}

	src := r
	if maxBytes > 0 {
		// Read one byte past maxBytes so an oversized stream is detected
		// cleanly without buffering unbounded data into memory or disk.
		src = io.LimitReader(r, maxBytes+1)
	}
	n, err := io.Copy(f, src)
	if err != nil {
		_ = f.Close()
		_ = os.Remove(dest)
		return wrapErr(err)
	}
	if err := f.Close(); err != nil {
		_ = os.Remove(dest)
		return wrapErr(err)
	}
	if maxBytes > 0 && n > maxBytes {
		_ = os.Remove(dest)
		return errors.New("file is too large")
	}
	return nil
}

func (b *Bot) sendText(chatID int64, text string, replyTo int) error {
	for i, part := range SplitText(text, SplitLen) {
		target := 0
		if i == 0 {
			target = replyTo
		}
		if err := b.sendTextPart(chatID, part, target); err != nil {
			return err
		}
	}
	return nil
}

// sendTextPart delivers one chunk with two layered fallbacks:
//  1. If Telegram rejects HTML entity parsing, retry the same chunk as plain
//     text with [[Name|id]] mentions stripped to display names.
//  2. If Telegram rejects the quoted message_id (for example because the user
//     deleted it while the model was thinking), retry without reply_parameters.
func (b *Bot) sendTextPart(chatID int64, part string, replyTo int) error {
	body := buildSendBody(chatID, part, replyTo)
	err := b.postJSON("sendMessage", body)
	if err != nil && body["parse_mode"] != nil && parseFailed(err) {
		plain := map[string]any{"chat_id": chatID, "text": PlainText(part)}
		addReplyParams(plain, replyTo)
		err = b.postJSON("sendMessage", plain)
	}
	if err != nil && replyTo != 0 && replyFailed(err) {
		return b.sendTextPart(chatID, part, 0)
	}
	return err
}

func buildSendBody(chatID int64, part string, replyTo int) map[string]any {
	formatted := FormatHTML(part)
	body := map[string]any{"chat_id": chatID, "text": PlainText(part)}
	if formatted != part && len(formatted) <= MaxMessageLen {
		body["text"] = formatted
		body["parse_mode"] = "HTML"
	}
	addReplyParams(body, replyTo)
	return body
}

func addReplyParams(body map[string]any, replyTo int) {
	if replyTo == 0 {
		return
	}
	body["reply_parameters"] = map[string]any{
		"message_id":                  replyTo,
		"allow_sending_without_reply": true,
	}
}

func (b *Bot) postJSON(method string, body map[string]any) error {
	return b.call(method, body, nil)
}

// call posts body to a Bot API method and decodes its "result" into result when non-nil.
func (b *Bot) call(method string, body map[string]any, result any) error {
	j, err := json.Marshal(body)
	if err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(context.Background(), http.MethodPost, b.methodURL(method), bytes.NewReader(j))
	if err != nil {
		return b.redactErr(method, err)
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := httpClient.Do(req)
	if err != nil {
		return b.redactErr(method, err)
	}
	defer func() { _ = resp.Body.Close() }()

	return b.decodeAPIResponse(method, resp, result)
}

func (b *Bot) sendMultipart(method, field string, chatID int64, path string) error {
	body, contentType, err := encodeMultipartFile(field, chatID, path)
	if err != nil {
		return fmt.Errorf("%s: %w", method, err)
	}
	req, err := http.NewRequestWithContext(context.Background(), http.MethodPost, b.methodURL(method), body)
	if err != nil {
		return b.redactErr(method, err)
	}
	req.Header.Set("Content-Type", contentType)
	resp, err := httpClient.Do(req)
	if err != nil {
		return b.redactErr(method, err)
	}
	defer func() { _ = resp.Body.Close() }()

	return b.checkAPIResponse(method, resp)
}

func encodeMultipartFile(field string, chatID int64, path string) (*bytes.Buffer, string, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, "", fmt.Errorf("open file: %w", err)
	}
	defer func() { _ = f.Close() }()

	var buf bytes.Buffer
	w := multipart.NewWriter(&buf)
	if err := w.WriteField("chat_id", strconv.FormatInt(chatID, 10)); err != nil {
		return nil, "", err
	}
	part, err := w.CreateFormFile(field, filepath.Base(path))
	if err != nil {
		return nil, "", err
	}
	if _, err := io.Copy(part, f); err != nil {
		return nil, "", err
	}
	if err := w.Close(); err != nil {
		return nil, "", err
	}
	return &buf, w.FormDataContentType(), nil
}

func (b *Bot) checkAPIResponse(method string, resp *http.Response) error {
	return b.decodeAPIResponse(method, resp, nil)
}

func (b *Bot) decodeAPIResponse(method string, resp *http.Response, result any) error {
	raw, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != http.StatusOK {
		return b.redactErr(method, fmt.Errorf("HTTP %d: %s", resp.StatusCode, string(raw)))
	}
	var tr struct {
		boolResponse
		Result json.RawMessage `json:"result"`
	}
	if err := json.Unmarshal(raw, &tr); err == nil && !tr.OK {
		return fmt.Errorf("%s: %s", method, tr.Description)
	}

	if result == nil {
		return nil
	}

	if err := json.Unmarshal(tr.Result, result); err != nil {
		return fmt.Errorf("%s: decode result: %w", method, err)
	}

	return nil
}

func (b *Bot) origin() string {
	if b.BaseURL != "" {
		return strings.TrimRight(b.BaseURL, "/")
	}
	return "https://api.telegram.org"
}

func (b *Bot) methodURL(method string) string {
	return fmt.Sprintf("%s/bot%s/%s", b.origin(), b.Token, method)
}

func (b *Bot) fileURL(filePath string) string {
	return fmt.Sprintf("%s/file/bot%s/%s", b.origin(), b.Token, strings.TrimLeft(filePath, "/"))
}

func (b *Bot) ctxOrRedact(ctx context.Context, op string, err error) error {
	if ctx.Err() != nil {
		return ctx.Err()
	}
	return b.redactErr(op, err)
}

func (b *Bot) redactErr(op string, err error) error {
	if err == nil {
		return nil
	}
	msg := err.Error()
	if b.Token != "" {
		msg = strings.ReplaceAll(msg, b.Token, "***")
	}
	return fmt.Errorf("%s: %s", op, msg)
}

// RunTypingLoop refreshes the Telegram "typing" chat action until ctx is canceled.
func RunTypingLoop(ctx context.Context, bot Messenger, chatID int64) {
	_ = bot.SendChatAction(chatID, "typing")
	ticker := time.NewTicker(TypingRefreshInterval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			_ = bot.SendChatAction(chatID, "typing")
		}
	}
}
