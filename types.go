package main

import (
	"time"

	"github.com/Preetam/chandra/openrouter"
)

// State persists Telegram offset, chat threads, and heartbeat checkpoints.
type State struct {
	Offset            int64                 `json:"offset"`
	Threads           map[string]ChatThread `json:"threads"`
	LastHeartbeatAt   int64                 `json:"last_heartbeat_at,omitempty"`
	LastWeeklyISOWeek string                `json:"last_weekly_iso_week,omitempty"`
}

type ChatThread struct {
	Summary string `json:"summary,omitempty"`
	Msgs    []Msg  `json:"msgs"`
}

// Msg mirrors OpenRouter chat messages: user/assistant text, assistant tool_calls,
// or tool results (role "tool" with tool_call_id).
type Msg struct {
	Role       string                `json:"role"`
	Content    string                `json:"content,omitempty"`
	ToolCalls  []openrouter.ToolCall `json:"tool_calls,omitempty"`
	ToolCallID string                `json:"tool_call_id,omitempty"`
	Name       string                `json:"name,omitempty"`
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
