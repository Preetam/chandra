package main

import (
	"encoding/json"
	"time"

	"github.com/Preetam/chandra/openrouter"
)

// State persists the Telegram offset and one transcript per chat.
// The heartbeat fields are kept so an existing state.json still round-trips.
type State struct {
	Offset            int64                 `json:"offset"`
	Threads           map[string]ChatThread `json:"threads"`
	LastHeartbeatAt   int64                 `json:"last_heartbeat_at,omitempty"`
	LastTidyAt        int64                 `json:"last_tidy_at,omitempty"`
	LastWeeklyISOWeek string                `json:"last_weekly_iso_week,omitempty"`
}

type ChatThread struct {
	Summary string       `json:"summary,omitempty"`
	Msgs    []Msg        `json:"msgs"`
	Pending *PendingTool `json:"pending,omitempty"`
}

// PendingTool is a tool call saved until the user replies /confirm.
// The handler does not run while this is set.
type PendingTool struct {
	Name string `json:"name"`
	Args string `json:"args"`
}

// Msg mirrors OpenRouter chat messages: user/assistant text, assistant tool_calls,
// or tool results (role "tool" with tool_call_id).
// Sender fields are kept on user messages so later turns still know who spoke.
type Msg struct {
	Role       string                `json:"role"`
	Content    string                `json:"content,omitempty"`
	ToolCalls  []openrouter.ToolCall `json:"tool_calls,omitempty"`
	ToolCallID string                `json:"tool_call_id,omitempty"`
	Name       string                `json:"name,omitempty"`
	Sender     string                `json:"sender,omitempty"`
	SenderID   int64                 `json:"sender_id,omitempty"`
	ChatID     int64                 `json:"chat_id,omitempty"`
	MessageID  int                   `json:"message_id,omitempty"`
	Time       string                `json:"time,omitempty"`
	// Reply fields are set only when the Telegram message replies to an earlier one.
	ReplyToID     int    `json:"reply_to_id,omitempty"`
	ReplyToSender string `json:"reply_to_sender,omitempty"`
	ReplyToText   string `json:"reply_to_text,omitempty"`
	// Voice is set when Content is the transcript of a Telegram voice note.
	Voice bool `json:"voice,omitempty"`
	// ImageRel is an inbox path for a JPEG, PNG, or GIF. Bytes are attached only while the message is recent.
	ImageRel string `json:"image_rel,omitempty"`
	// AttachRel is the inbox path of a file on this message.
	// AttachMIME, AttachName, and AttachSize describe it. Image bytes are sent only while the message is recent.
	AttachRel  string `json:"attach_rel,omitempty"`
	AttachMIME string `json:"attach_mime,omitempty"`
	AttachName string `json:"attach_name,omitempty"`
	AttachSize int64  `json:"attach_size,omitempty"`
	// Reasoning is kept only for the next model request in this turn. It is not saved.
	Reasoning        string          `json:"-"`
	ReasoningDetails json.RawMessage `json:"-"`
}

func (s *State) getOrInitThread(chatID string) ChatThread {
	if s.Threads == nil {
		s.Threads = map[string]ChatThread{}
	}
	t, ok := s.Threads[chatID]
	if !ok {
		t = ChatThread{Msgs: []Msg{}}
	}
	return t
}

// InboundEnvelope wraps a user message with metadata for the model.
type InboundEnvelope struct {
	Timestamp time.Time
	ChatID    int64
	MessageID int
	Sender    string
	Channel   string
}
