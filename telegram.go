package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"html"
	"io"
	"mime/multipart"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"
)

const (
	telegramMaxMessageLen = 4096
	telegramSplitLen      = 4000
	typingRefreshInterval = 4 * time.Second
)

// messenger is how a turn talks to Telegram. Tests substitute a fake.
type messenger interface {
	SendMessage(chatID int64, text string) error
	SendReply(chatID int64, text string, replyTo int) error
	SendChatAction(chatID int64, action string) error
	SendPhoto(chatID int64, path string) error
	SendDocument(chatID int64, path string) error
	DownloadFile(ctx context.Context, fileID, dest string, maxBytes int64) error
}

type TelegramBot struct {
	Token string
	// BaseURL overrides the API origin in tests. Empty means https://api.telegram.org.
	BaseURL string
}

type telegramBoolResponse struct {
	OK          bool   `json:"ok"`
	Description string `json:"description,omitempty"`
}

type telegramResponse struct {
	OK     bool     `json:"ok"`
	Result []Update `json:"result"`
}

type Update struct {
	UpdateID int64    `json:"update_id"`
	Message  *Message `json:"message"`
}

type Message struct {
	MessageID      int         `json:"message_id"`
	Chat           Chat        `json:"chat"`
	From           *User       `json:"from,omitempty"`
	Date           int64       `json:"date"`
	Text           string      `json:"text"`
	Caption        string      `json:"caption,omitempty"`
	Photo          []PhotoSize `json:"photo,omitempty"`
	Document       *Document   `json:"document,omitempty"`
	Voice          *Voice      `json:"voice,omitempty"`
	ReplyToMessage *Message    `json:"reply_to_message,omitempty"`
}

// Voice is a Telegram voice note. The file is Ogg/Opus.
type Voice struct {
	FileID   string `json:"file_id"`
	Duration int    `json:"duration,omitempty"`
	MimeType string `json:"mime_type,omitempty"`
	FileSize int64  `json:"file_size,omitempty"`
}

type PhotoSize struct {
	FileID   string `json:"file_id"`
	FileSize int64  `json:"file_size,omitempty"`
	Width    int    `json:"width,omitempty"`
	Height   int    `json:"height,omitempty"`
}

type Document struct {
	FileID   string `json:"file_id"`
	FileName string `json:"file_name,omitempty"`
	MimeType string `json:"mime_type,omitempty"`
	FileSize int64  `json:"file_size,omitempty"`
}

type User struct {
	ID        int64  `json:"id"`
	FirstName string `json:"first_name"`
	LastName  string `json:"last_name"`
	Username  string `json:"username"`
}

type Chat struct {
	ID   int64  `json:"id"`
	Type string `json:"type"`
}

func (b *TelegramBot) GetUpdates(ctx context.Context, offset int64) ([]Update, error) {
	url := fmt.Sprintf("%s?offset=%d&timeout=30", b.methodURL("getUpdates"), offset)
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, b.redactErr("getUpdates", err)
	}
	resp, err := telegramHTTP.Do(req)
	if err != nil {
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		return nil, b.redactErr("getUpdates", err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, b.redactErr("getUpdates read", err)
	}

	var tr telegramResponse
	if err := json.Unmarshal(body, &tr); err != nil {
		return nil, b.redactErr("getUpdates parse", err)
	}
	if !tr.OK {
		return nil, b.redactErr("getUpdates", fmt.Errorf("telegram error: %s", string(body)))
	}
	return tr.Result, nil
}

func (b *TelegramBot) SendMessage(chatID int64, text string) error {
	return b.sendText(chatID, text, 0)
}

// SendReply quotes an earlier message in the same chat. A missing target is sent as a normal message.
func (b *TelegramBot) SendReply(chatID int64, text string, replyTo int) error {
	return b.sendText(chatID, text, replyTo)
}

func (b *TelegramBot) sendText(chatID int64, text string, replyTo int) error {
	parts := splitTelegramText(text, telegramSplitLen)
	for i, part := range parts {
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

func (b *TelegramBot) sendTextPart(chatID int64, part string, replyTo int) error {
	formatted := telegramHTML(part)
	body := map[string]any{"chat_id": chatID, "text": part}
	if formatted != part && len(formatted) <= telegramMaxMessageLen {
		body["text"] = formatted
		body["parse_mode"] = "HTML"
	}
	addReply(body, replyTo)
	err := b.postJSON("sendMessage", body)
	if err != nil && body["parse_mode"] != nil && telegramParseFailed(err) {
		plain := map[string]any{"chat_id": chatID, "text": telegramPlain(part)}
		addReply(plain, replyTo)
		err = b.postJSON("sendMessage", plain)
	}
	if err != nil && replyTo != 0 && telegramReplyFailed(err) {
		return b.sendTextPart(chatID, part, 0)
	}
	return err
}

func addReply(body map[string]any, replyTo int) {
	if replyTo == 0 {
		return
	}
	body["reply_parameters"] = map[string]any{
		"message_id":                  replyTo,
		"allow_sending_without_reply": true,
	}
}

var (
	reTelegramHeading = regexp.MustCompile(`^#{1,6}\s+(.+)$`)
	reTelegramBold2   = regexp.MustCompile(`\*\*([^*\n]+?)\*\*`)
	reTelegramBold    = regexp.MustCompile(`(^|[^\pL\pN*])\*([^*\n]+?)\*`)
	reTelegramItalic  = regexp.MustCompile(`(^|[^\pL\pN_])_([^_\n]+?)_`)
	reTelegramMention = regexp.MustCompile(`\[\[([^\[\]|\n]+)\|([1-9][0-9]{0,18})\]\]`)
)

// telegramHTML turns a small bit of the model's markup into Telegram HTML.
// Headings become a bold line. *bold*, **bold**, and _italic_ render. Everything else stays text.
func telegramHTML(s string) string {
	s, mentions := telegramHoldMentions(s)
	lines := strings.Split(s, "\n")
	for i, line := range lines {
		heading := false
		if m := reTelegramHeading.FindStringSubmatch(line); m != nil {
			line = m[1]
			heading = true
		}
		line = html.EscapeString(line)
		line = reTelegramBold2.ReplaceAllString(line, `<b>$1</b>`)
		line = reTelegramBold.ReplaceAllString(line, `$1<b>$2</b>`)
		line = reTelegramItalic.ReplaceAllString(line, `$1<i>$2</i>`)
		if heading && !strings.Contains(line, "<b>") {
			line = "<b>" + line + "</b>"
		}
		lines[i] = line
	}
	out := strings.Join(lines, "\n")
	for i, mention := range mentions {
		out = strings.ReplaceAll(out, telegramMentionToken(i), mention)
	}
	return out
}

// telegramPlain is the text used when Telegram rejects the formatted message.
func telegramPlain(s string) string {
	return reTelegramMention.ReplaceAllStringFunc(s, func(m string) string {
		sub := reTelegramMention.FindStringSubmatch(m)
		name := strings.TrimSpace(sub[1])
		if name == "" {
			return m
		}
		return name
	})
}

func telegramHoldMentions(s string) (string, []string) {
	var mentions []string
	out := reTelegramMention.ReplaceAllStringFunc(s, func(m string) string {
		sub := reTelegramMention.FindStringSubmatch(m)
		name := strings.TrimSpace(sub[1])
		if name == "" {
			return m
		}
		mentions = append(mentions, `<a href="tg://user?id=`+sub[2]+`">`+html.EscapeString(name)+`</a>`)
		return telegramMentionToken(len(mentions) - 1)
	})
	return out, mentions
}

func telegramMentionToken(i int) string {
	return "\x00M" + strconv.Itoa(i) + "\x00"
}

func telegramParseFailed(err error) bool {
	if err == nil {
		return false
	}
	msg := strings.ToLower(err.Error())
	return strings.Contains(msg, "can't parse") || strings.Contains(msg, "parse entities")
}

func telegramReplyFailed(err error) bool {
	if err == nil {
		return false
	}
	msg := strings.ToLower(err.Error())
	return strings.Contains(msg, "not found") && strings.Contains(msg, "repl")
}

func (b *TelegramBot) SendPhoto(chatID int64, path string) error {
	return b.sendMultipart("sendPhoto", "photo", chatID, path)
}

func (b *TelegramBot) SendDocument(chatID int64, path string) error {
	return b.sendMultipart("sendDocument", "document", chatID, path)
}

func (b *TelegramBot) SendChatAction(chatID int64, action string) error {
	return b.postJSON("sendChatAction", map[string]any{"chat_id": chatID, "action": action})
}

var telegramHTTP = &http.Client{Timeout: 45 * time.Second}

func (b *TelegramBot) postJSON(method string, body map[string]any) error {
	url := b.methodURL(method)
	j, err := json.Marshal(body)
	if err != nil {
		return err
	}

	req, err := http.NewRequest(http.MethodPost, url, bytes.NewReader(j))
	if err != nil {
		return b.redactErr(method, err)
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := telegramHTTP.Do(req)
	if err != nil {
		return b.redactErr(method, err)
	}
	defer resp.Body.Close()

	raw, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != http.StatusOK {
		return b.redactErr(method, fmt.Errorf("HTTP %d: %s", resp.StatusCode, string(raw)))
	}

	var tr telegramBoolResponse
	if err := json.Unmarshal(raw, &tr); err == nil && !tr.OK {
		return fmt.Errorf("%s: %s", method, tr.Description)
	}
	return nil
}

// redactErr returns an error safe to log: net/http includes the request URL, which contains the bot token.
func (b *TelegramBot) redactErr(op string, err error) error {
	if err == nil {
		return nil
	}
	msg := err.Error()
	if b.Token != "" {
		msg = strings.ReplaceAll(msg, b.Token, "***")
	}
	return fmt.Errorf("%s: %s", op, msg)
}

func (b *TelegramBot) sendMultipart(method, field string, chatID int64, path string) error {
	f, err := os.Open(path)
	if err != nil {
		return fmt.Errorf("%s: open file: %w", method, err)
	}
	defer f.Close()

	var buf bytes.Buffer
	w := multipart.NewWriter(&buf)
	if err := w.WriteField("chat_id", strconv.FormatInt(chatID, 10)); err != nil {
		return err
	}
	part, err := w.CreateFormFile(field, filepath.Base(path))
	if err != nil {
		return err
	}
	if _, err := io.Copy(part, f); err != nil {
		return b.redactErr(method, err)
	}
	if err := w.Close(); err != nil {
		return err
	}

	url := b.methodURL(method)
	req, err := http.NewRequest(http.MethodPost, url, &buf)
	if err != nil {
		return b.redactErr(method, err)
	}
	req.Header.Set("Content-Type", w.FormDataContentType())
	resp, err := telegramHTTP.Do(req)
	if err != nil {
		return b.redactErr(method, err)
	}
	defer resp.Body.Close()

	raw, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != http.StatusOK {
		return b.redactErr(method, fmt.Errorf("HTTP %d: %s", resp.StatusCode, string(raw)))
	}
	var tr telegramBoolResponse
	if err := json.Unmarshal(raw, &tr); err == nil && !tr.OK {
		return fmt.Errorf("%s: %s", method, tr.Description)
	}
	return nil
}

func (b *TelegramBot) origin() string {
	if b.BaseURL != "" {
		return strings.TrimRight(b.BaseURL, "/")
	}
	return "https://api.telegram.org"
}

func (b *TelegramBot) methodURL(method string) string {
	return b.origin() + "/bot" + b.Token + "/" + method
}

// DownloadFile saves a Telegram file to dest. It stops at maxBytes.
func (b *TelegramBot) DownloadFile(ctx context.Context, fileID, dest string, maxBytes int64) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, b.methodURL("getFile")+"?file_id="+url.QueryEscape(fileID), nil)
	if err != nil {
		return b.redactErr("getFile", err)
	}
	resp, err := telegramHTTP.Do(req)
	if err != nil {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		return b.redactErr("getFile", err)
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return b.redactErr("getFile", err)
	}
	var parsed struct {
		OK          bool   `json:"ok"`
		Description string `json:"description"`
		Result      struct {
			FilePath string `json:"file_path"`
			FileSize int64  `json:"file_size"`
		} `json:"result"`
	}
	if err := json.Unmarshal(body, &parsed); err != nil {
		return b.redactErr("getFile", err)
	}
	if !parsed.OK || parsed.Result.FilePath == "" {
		return b.redactErr("getFile", fmt.Errorf("%s", parsed.Description))
	}
	if parsed.Result.FileSize > maxBytes && maxBytes > 0 {
		return fmt.Errorf("file is too large")
	}
	if strings.Contains(parsed.Result.FilePath, "..") {
		return fmt.Errorf("getFile: unexpected file path")
	}

	fileReq, err := http.NewRequestWithContext(ctx, http.MethodGet, b.origin()+"/file/bot"+b.Token+"/"+parsed.Result.FilePath, nil)
	if err != nil {
		return b.redactErr("download", err)
	}
	fileResp, err := telegramHTTP.Do(fileReq)
	if err != nil {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		return b.redactErr("download", err)
	}
	defer fileResp.Body.Close()
	if fileResp.StatusCode != http.StatusOK {
		return b.redactErr("download", fmt.Errorf("HTTP %d", fileResp.StatusCode))
	}

	f, err := os.OpenFile(dest, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o600)
	if err != nil {
		return err
	}
	defer f.Close()
	n, err := io.Copy(f, io.LimitReader(fileResp.Body, maxBytes+1))
	if err != nil {
		os.Remove(dest)
		return b.redactErr("download", err)
	}
	if maxBytes > 0 && n > maxBytes {
		os.Remove(dest)
		return fmt.Errorf("file is too large")
	}
	return nil
}

func runTypingLoop(ctx context.Context, bot messenger, chatID int64) {
	_ = bot.SendChatAction(chatID, "typing")
	ticker := time.NewTicker(typingRefreshInterval)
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

// splitTelegramText breaks a reply into messages Telegram will accept.
// A failed later part is not retried by the caller; earlier parts may already
// have been delivered.
func splitTelegramText(s string, max int) []string {
	if isNoResponse(s) {
		return nil
	}
	if strings.TrimSpace(s) == "" {
		return []string{ensureTelegramReply(s)}
	}
	if max < 1 {
		max = telegramSplitLen
	}
	var parts []string
	for len(s) > 0 {
		if len(s) <= max {
			parts = append(parts, s)
			break
		}
		cut := max
		for cut > 0 && !utf8.RuneStart(s[cut]) {
			cut--
		}
		if cut == 0 {
			cut = max
		}
		window := s[:cut]
		if i := strings.LastIndex(window, "\n"); i >= max/2 {
			cut = i + 1
		} else if i := strings.LastIndex(window, " "); i >= max/2 {
			cut = i + 1
		}
		part := strings.TrimRight(s[:cut], "\n")
		if part == "" {
			part = s[:cut]
		}
		parts = append(parts, part)
		s = strings.TrimLeft(s[cut:], "\n")
	}
	return parts
}

func truncateTelegramText(s string, max int) string {
	if max <= 0 || len(s) <= max {
		return s
	}
	const suffix = "…"
	room := max - len(suffix)
	if room < 1 {
		return suffix[:max]
	}
	return s[:room] + suffix
}

func formatTelegramError(err error) string {
	if err == nil {
		return "Unknown error."
	}
	// Don't forward internal error text (may contain secrets or API noise).
	return "Something went wrong. Try again in a moment."
}

func senderLabel(m *Message) string {
	if m.From == nil {
		return "user"
	}
	if m.From.Username != "" {
		return m.From.Username
	}
	s := m.From.FirstName
	if m.From.LastName != "" {
		s += " " + m.From.LastName
	}
	return s
}
