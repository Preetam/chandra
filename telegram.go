package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

const (
	telegramAPIBase       = "https://api.telegram.org/bot"
	telegramMaxMessageLen = 4096
	typingRefreshInterval = 4 * time.Second
)

type TelegramBot struct {
	Token string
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
	MessageID int    `json:"message_id"`
	Chat      Chat   `json:"chat"`
	From      *User  `json:"from,omitempty"`
	Date      int64  `json:"date"`
	Text      string `json:"text"`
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

func (b *TelegramBot) GetUpdates(offset int64) ([]Update, error) {
	url := fmt.Sprintf("%s%s/getUpdates?offset=%d&timeout=30", telegramAPIBase, b.Token, offset)
	resp, err := http.Get(url)
	if err != nil {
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
	if strings.TrimSpace(text) == "" {
		text = ensureTelegramReply(text)
	}
	text = truncateTelegramText(text, telegramMaxMessageLen)
	return b.postJSON("sendMessage", map[string]any{"chat_id": chatID, "text": text})
}

func (b *TelegramBot) SendChatAction(chatID int64, action string) error {
	return b.postJSON("sendChatAction", map[string]any{"chat_id": chatID, "action": action})
}

func (b *TelegramBot) postJSON(method string, body map[string]any) error {
	url := fmt.Sprintf("%s%s/%s", telegramAPIBase, b.Token, method)
	j, err := json.Marshal(body)
	if err != nil {
		return err
	}

	resp, err := http.Post(url, "application/json", bytes.NewReader(j))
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

func runTypingLoop(ctx context.Context, bot *TelegramBot, chatID int64) {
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
