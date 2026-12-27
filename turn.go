package main

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"path/filepath"
	"slices"
	"time"

	"github.com/Preetam/chandra/internal/agent"
	"github.com/Preetam/chandra/internal/telegram"
)

// runUserBatchTurn runs a coalesced batch of inbound updates (or a single
// queued slash command) for one chat. The user messages are persisted to
// state.json before calling the LLM so a crash or cancellation never loses
// what the user sent; the snapshot passed to Engine.RunTurn is cloned so the
// engine can append turn-local messages without aliasing app.state.
func (a *app) runUserBatchTurn(ctx context.Context, chatKey string, gen int, batch []telegram.Update) {
	last := batch[len(batch)-1]
	chatID := last.Message.Chat.ID
	typingCtx, stopTyping := context.WithCancel(ctx)
	defer stopTyping()
	go telegram.RunTypingLoop(typingCtx, a.bot, chatID)

	if len(batch) == 1 && a.handleQueuedCommand(ctx, chatKey, gen, batch[0]) {
		return
	}
	msgs, ok := a.ingestBatch(ctx, chatID, batch)
	if !ok || !a.stillCurrent(chatKey, gen) {
		return
	}
	snapshot, ok, saveErr := a.recordUserMessages(chatKey, gen, msgs)
	if saveErr != nil {
		_ = a.bot.SendMessage(chatID, telegram.SafeError(saveErr))
		return
	}
	if !ok {
		return
	}
	a.executeAndDeliverUserTurn(ctx, chatKey, gen, last.Message, snapshot, len(msgs))
}

func (a *app) handleQueuedCommand(ctx context.Context, chatKey string, gen int, u telegram.Update) bool {
	switch telegram.Command(telegram.Text(u.Message)) {
	case "start", "help":
		if a.stillCurrent(chatKey, gen) {
			_ = a.bot.SendMessage(u.Message.Chat.ID, helpText)
		}
		return true
	case "confirm":
		a.runConfirm(ctx, chatKey, gen, u)
		return true
	case "heartbeat":
		a.runManualHeartbeat(ctx, chatKey, gen, u)
		return true
	default:
		return false
	}
}

func (a *app) recordUserMessages(chatKey string, gen int, msgs []agent.Message) (agent.Thread, bool, error) {
	a.mu.Lock()
	defer a.mu.Unlock()

	if a.slotLocked(chatKey).gen != gen {
		return agent.Thread{}, false, nil
	}
	thread := a.state.Thread(chatKey)
	thread.Pending = nil
	thread.Msgs = appendAndCap(thread.Msgs, msgs...)
	a.state.Threads[chatKey] = thread
	if err := a.saveStateLocked(); err != nil {
		slog.Error("save state", "err", err.Error())
		return agent.Thread{}, false, err
	}
	thread.Msgs = slices.Clone(thread.Msgs)
	return thread, true, nil
}

func (a *app) executeAndDeliverUserTurn(ctx context.Context, chatKey string, gen int, msg *telegram.Message, snapshot agent.Thread, batchSize int) {
	turnCtx, cancel := context.WithTimeout(ctx, agent.TurnTimeout)
	defer cancel()

	a.compactIfNeeded(turnCtx, &snapshot)
	env := agent.InboundEnvelope{
		Timestamp: time.Unix(msg.Date, 0),
		ChatID:    msg.Chat.ID,
		MessageID: msg.MessageID,
		Sender:    telegram.SenderLabel(msg),
		Channel:   "telegram",
	}
	engine := *a.engine
	engine.BatchSize = batchSize

	stopThinking := a.showThinking(turnCtx, msg, &engine)
	outcome, err := engine.RunTurn(turnCtx, snapshot, env, a.workspace.LoadPersona(), a.workspace.LoadMemory())
	stopThinking()

	if err != nil || ctx.Err() != nil {
		outcome.Pending = nil
	}
	if !a.persistTurnOutcome(chatKey, gen, snapshot, outcome, err == nil && ctx.Err() == nil) {
		return
	}
	if err != nil {
		a.sendModelError(ctx, msg.Chat.ID, err)
		return
	}
	a.deliver(ctx, msg.Chat.ID, msg.MessageID, outcome.Reply, outcome.Outbound)
	a.scheduleIdleConsolidation(chatKey, msg.Chat.ID, gen)
}

func (a *app) compactIfNeeded(ctx context.Context, thread *agent.Thread) {
	if agent.EstimateTokens(*thread) > agent.ToolCompressThreshold {
		if err := agent.CompressToolRounds(ctx, a.llm, a.model, thread); err != nil {
			logModelErr(err)
		}
	}
	if agent.EstimateTokens(*thread) > agent.TokenThreshold {
		if err := agent.SummarizeThread(ctx, a.llm, a.model, thread); err != nil {
			logModelErr(err)
		}
	}
}

func (a *app) persistTurnOutcome(chatKey string, gen int, snapshot agent.Thread, outcome agent.TurnOutcome, ok bool) bool {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.slotLocked(chatKey).gen != gen {
		return false
	}
	if ok {
		snapshot.Msgs = appendAndCap(snapshot.Msgs, outcome.Persisted...)
	}
	snapshot.Pending = outcome.Pending
	a.state.Threads[chatKey] = snapshot
	if err := a.saveStateLocked(); err != nil {
		slog.Error("save state", "err", err.Error())
	}
	return true
}

func (a *app) sendModelError(ctx context.Context, chatID int64, err error) {
	if errors.Is(err, context.Canceled) {
		if ctx.Err() != nil && a.root.Err() == nil {
			_ = a.bot.SendMessage(chatID, "Cancelled.")
		}
		return
	}
	if errors.Is(err, context.DeadlineExceeded) {
		_ = a.bot.SendMessage(chatID, "That took too long. Try again, or /reset if the conversation is too long.")
		return
	}
	logModelErr(err)
	_ = a.bot.SendMessage(chatID, telegram.SafeError(err))
}

func (a *app) runConfirm(ctx context.Context, chatKey string, gen int, u telegram.Update) {
	chatID := u.Message.Chat.ID
	pending, ok := a.takePending(chatKey, gen)
	if !ok {
		if a.stillCurrent(chatKey, gen) {
			_ = a.bot.SendMessage(chatID, "Nothing is waiting for confirmation.")
		}
		return
	}
	callCtx, cancel := context.WithTimeout(ctx, agent.ToolExecTimeout+time.Second)
	defer cancel()
	res, err := a.registry.Call(callCtx, pending.Name, pending.Args)
	out := agent.TruncateToolResult(formatConfirmResult(res.Text, err))
	if !a.commitConfirm(chatKey, gen, out) {
		return
	}
	a.deliver(ctx, chatID, u.Message.MessageID, out, res.Outbound)
}

func (a *app) takePending(chatKey string, gen int) (*agent.PendingTool, bool) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.slotLocked(chatKey).gen != gen {
		return nil, false
	}
	p := a.state.Thread(chatKey).Pending
	return p, p != nil
}

func (a *app) commitConfirm(chatKey string, gen int, out string) bool {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.slotLocked(chatKey).gen != gen {
		return false
	}
	thread := a.state.Thread(chatKey)
	thread.Msgs = appendAndCap(thread.Msgs, agent.Message{Role: agent.RoleAssistant, Content: out})
	thread.Pending = nil
	a.state.Threads[chatKey] = thread
	_ = a.saveStateLocked()
	return true
}

func formatConfirmResult(text string, err error) string {
	if err == nil {
		return text
	}
	switch {
	case errors.Is(err, context.Canceled):
		return "Cancelled."
	case errors.Is(err, context.DeadlineExceeded):
		return "Error: timed out"
	default:
		return "Error: " + agent.ClipToolErr(err)
	}
}

func (a *app) deliver(ctx context.Context, chatID int64, replyTo int, text string, files []agent.OutboundFile) {
	if ctx.Err() != nil {
		return
	}
	if !telegram.IsNoResponse(text) {
		if err := a.sendText(chatID, text, replyTo); err != nil {
			slog.Error("send message", "chat_id", chatID, "err", err.Error())
		}
	}
	for _, f := range files {
		if err := a.sendOutboundFile(chatID, f); err != nil {
			slog.Error("send file", "chat_id", chatID, "path", f.Path, "err", err.Error())
			_ = a.bot.SendMessage(chatID, fmt.Sprintf("I couldn't send %s.", filepath.Base(f.Path)))
		}
	}
}

func (a *app) sendText(chatID int64, text string, replyTo int) error {
	if replyTo != 0 {
		return a.bot.SendReply(chatID, text, replyTo)
	}
	return a.bot.SendMessage(chatID, text)
}

func (a *app) sendOutboundFile(chatID int64, f agent.OutboundFile) error {
	if f.Kind == "photo" {
		return a.bot.SendPhoto(chatID, f.Path)
	}
	return a.bot.SendDocument(chatID, f.Path)
}

func appendAndCap(msgs []agent.Message, added ...agent.Message) []agent.Message {
	return agent.TrimToTokenLimit(append(msgs, added...), agent.MaxTranscriptTokens)
}

func logModelErr(err error) {
	slog.Error("model error", "err", err.Error())
}
