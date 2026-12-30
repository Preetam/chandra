// Package agent implements Chandra's LLM turn loop, tool registry, prompt
// assembly, and transcript compaction. It depends only on openrouter and the
// workspace.Store interface, with no Telegram coupling.
package agent

import (
	"context"
	"encoding/json"
	"time"

	"github.com/Preetam/chandra/internal/workspace"
	"github.com/Preetam/chandra/openrouter"
)

const (
	// Timezone is the household's local IANA timezone.
	Timezone = "America/Los_Angeles"
	// DefaultModel is used when OPENROUTER_MODEL is unset.
	DefaultModel = "deepseek/deepseek-v4.1-flash-1214"
	// TokenThreshold triggers thread summarization (leaving ~200K buffer under 1M context).
	TokenThreshold = 800_000
	// MaxTranscriptTokens is the hard persisted token ceiling if summarization fails.
	MaxTranscriptTokens = 850_000
	// ToolCompressThreshold triggers summarization of earlier completed tool blocks.
	ToolCompressThreshold = 200_000
	// MaxToolResultChars caps one tool output persisted to state.json.
	MaxToolResultChars = 64_000
	// MaxToolRounds stops a turn that keeps calling tools without answering. It
	// only guards against a loop, since the timeouts below bound a turn's length,
	// so it sits well above the 16 rounds the busiest maintenance pass has used.
	MaxToolRounds = 24
	// MaxOutboundFiles caps files queued by send_file in a single reply.
	MaxOutboundFiles = 5
	// TurnTimeout bounds an interactive chat turn or due reminder turn.
	TurnTimeout = 3 * time.Minute
	// HeartbeatTimeout bounds a max-reasoning scheduled heartbeat turn.
	HeartbeatTimeout = 5 * time.Minute
	// NightlyTidyTimeout bounds the 2:30 AM max-reasoning maintenance pass.
	NightlyTidyTimeout = 10 * time.Minute

	bytesPerToken         = 4
	imageAttachWindow     = 1
	maxToolCompressIters  = 12
	summarizeCompressTemp = 0.2
)

// Message role, sender, reasoning effort, and built-in tool name constants.
const (
	RoleSystem    = "system"
	RoleUser      = "user"
	RoleAssistant = "assistant"
	RoleTool      = "tool"

	SenderSystem = "system"

	EffortHigh = "high"
	EffortMax  = "max"

	ToolListFiles  = "list_files"
	ToolReadFile   = "read_file"
	ToolWriteFile  = "write_file"
	ToolEditFile   = "edit_file"
	ToolDeleteFile = "delete_file"
	ToolSendFile   = "send_file"
	ToolEval       = "mz_eval"
)

// LoadTimezone returns the configured household location, falling back to time.Local.
func LoadTimezone() *time.Location {
	loc, err := time.LoadLocation(Timezone)
	if err != nil {
		return time.Local
	}
	return loc
}

// Completer is the narrow OpenRouter interface required by the agent loop.
// Tests substitute a testify/mock implementation.
type Completer interface {
	ChatCompletion(ctx context.Context, req *openrouter.ChatCompletionRequest) (*openrouter.ChatCompletionResponse, error)
}

// StreamingCompleter is a Completer that can also report a completion's
// reasoning and sources while it is being generated.
type StreamingCompleter interface {
	ChatCompletionStream(ctx context.Context, req *openrouter.ChatCompletionRequest,
		onEvent func(openrouter.StreamEvent)) (*openrouter.ChatCompletionResponse, error)
}

// OutboundFile is a workspace file queued by a tool to deliver with the reply.
type OutboundFile struct {
	Path string
	Kind string // "photo" or "document"
}

// ToolResult is the structured output of one tool invocation. Returning viewed
// media and outbound files explicitly removes hidden context.Value side-channels.
type ToolResult struct {
	Text     string
	Viewed   *workspace.ViewedMedia
	Outbound []OutboundFile
}

// State persists the Telegram polling offset, per-chat transcripts, and
// scheduled run timestamps in state.json.
type State struct {
	Offset          int64             `json:"offset"`
	Threads         map[string]Thread `json:"threads"`
	LastHeartbeatAt int64             `json:"last_heartbeat_at,omitempty"`
	LastTidyAt      int64             `json:"last_tidy_at,omitempty"`
	// ThinkingOff holds the Telegram user IDs who turned off the live view of
	// the model's reasoning. Everyone else sees it.
	ThinkingOff map[int64]bool `json:"thinking_off,omitempty"`
}

// Thread returns the chat thread for key, initializing the map/entry if needed.
func (s *State) Thread(key string) Thread {
	if s.Threads == nil {
		s.Threads = map[string]Thread{}
	}
	t, ok := s.Threads[key]
	if !ok {
		t = Thread{Msgs: []Message{}}
		s.Threads[key] = t
	}
	return t
}

// Thread stores one chat's rolling summary, recent messages, and pending tool.
type Thread struct {
	Summary string       `json:"summary,omitempty"`
	Msgs    []Message    `json:"msgs"`
	Pending *PendingTool `json:"pending,omitempty"`
}

// PendingTool records a confirmation-gated tool call until the user sends /confirm.
type PendingTool struct {
	Name string `json:"name"`
	Args string `json:"args"`
}

// Message mirrors one persisted chat message (user, assistant, or tool).
type Message struct {
	Role             string                `json:"role"`
	Content          string                `json:"content,omitempty"`
	ToolCalls        []openrouter.ToolCall `json:"tool_calls,omitempty"`
	ToolCallID       string                `json:"tool_call_id,omitempty"`
	Name             string                `json:"name,omitempty"`
	Sender           string                `json:"sender,omitempty"`
	SenderID         int64                 `json:"sender_id,omitempty"`
	ChatID           int64                 `json:"chat_id,omitempty"`
	MessageID        int                   `json:"message_id,omitempty"`
	Time             string                `json:"time,omitempty"`
	ReplyToID        int                   `json:"reply_to_id,omitempty"`
	ReplyToSender    string                `json:"reply_to_sender,omitempty"`
	ReplyToText      string                `json:"reply_to_text,omitempty"`
	Voice            bool                  `json:"voice,omitempty"`
	ImageRel         string                `json:"image_rel,omitempty"`
	AttachRel        string                `json:"attach_rel,omitempty"`
	AttachMIME       string                `json:"attach_mime,omitempty"`
	AttachName       string                `json:"attach_name,omitempty"`
	AttachSize       int64                 `json:"attach_size,omitempty"`
	Reasoning        string                `json:"-"`
	ReasoningDetails json.RawMessage       `json:"-"`
}

// InboundEnvelope carries logging metadata for one turn.
type InboundEnvelope struct {
	Timestamp time.Time
	ChatID    int64
	MessageID int
	Sender    string
	Channel   string
}

// TurnOutcome holds the full result of one Engine.RunTurn call.
type TurnOutcome struct {
	Persisted []Message
	Reply     string
	Pending   *PendingTool
	Outbound  []OutboundFile
}
