package main

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/Preetam/chandra/internal/agent"
	"github.com/Preetam/chandra/internal/telegram"
	"github.com/Preetam/chandra/internal/workspace"
	"github.com/Preetam/chandra/openrouter"
)

const (
	maxQueuedPerChat = 4
	replyQuoteRunes  = 240
	shutdownWait     = 8 * time.Second
)

// idleConsolidateDelay is how long a chat must stay quiet before running
// warm-cache post-chat memory consolidation. Tests shorten it.
var idleConsolidateDelay = 4 * time.Minute

// inboundBatchDelay coalesces rapid-fire messages and multi-photo albums into
// one turn so Chandra never contradicts itself across two back-to-back replies.
// Tests shorten or zero it.
var inboundBatchDelay = 1500 * time.Millisecond

const helpText = `Send a message, a photo, or a voice note. I can answer, use tools, and send files back.

/cancel stops the current task
/reset clears this conversation
/confirm runs an action that asked for confirmation
/heartbeat runs a heartbeat check on demand
/memory runs a deep memory update now`

var (
	errImageTooLarge = errors.New("image is too large")
	errPhotoTooLarge = errors.New("photo is too large")
	errFileTooLarge  = errors.New("file is too large")
	errUnheard       = errors.New("voice note was not heard")
)

// transcriber converts Telegram voice notes into text.
type transcriber interface {
	Transcribe(ctx context.Context, audio []byte, format string) (string, error)
}

type chatRun struct {
	cancel      context.CancelFunc
	gen         int
	preemptible bool
}

// appConfig groups dependencies required to construct an app.
type appConfig struct {
	Bot         telegram.Messenger
	LLM         agent.Completer
	Model       string
	Provider    *openrouter.ProviderConfig
	Layout      workspace.Layout
	Workspace   workspace.Store
	Registry    *agent.Registry
	Allowed     map[int64]struct{}
	GroupID     int64
	PrimaryUser int64
	State       *agent.State
	Root        context.Context
}

// app coordinates Telegram updates, per-chat serialization, inbound media
// ingestion, and scheduled background passes.
type app struct {
	mu                   sync.Mutex
	bot                  telegram.Messenger
	llm                  agent.Completer
	model                string
	layout               workspace.Layout
	workspace            workspace.Store
	registry             *agent.Registry
	allowed              map[int64]struct{}
	groupID              int64
	primaryChatID        int64
	state                *agent.State
	root                 context.Context
	engine               *agent.Engine
	speech               transcriber
	tidyRunning          bool
	lastReminderAt       time.Time
	lastHeartbeatAttempt time.Time
	lastTidyAttempt      time.Time

	runs           map[string]*chatRun
	queues         map[string][]telegram.Update
	gen            map[string]int
	idleTimers     map[string]*time.Timer
	batchTimers    map[string]*time.Timer
	batchSeq       map[string]int
	pendingBatches map[string][]telegram.Update
	wg             sync.WaitGroup
}

func newApp(cfg appConfig) *app {
	ws := cfg.Workspace
	if ws == nil {
		ws = workspace.New(cfg.Layout)
	}
	primaryChat := resolvePrimaryChat(cfg.GroupID, cfg.PrimaryUser, cfg.Allowed)
	a := &app{
		bot:            cfg.Bot,
		llm:            cfg.LLM,
		model:          cfg.Model,
		layout:         cfg.Layout,
		workspace:      ws,
		registry:       cfg.Registry,
		allowed:        cfg.Allowed,
		groupID:        cfg.GroupID,
		primaryChatID:  primaryChat,
		state:          cfg.State,
		root:           cfg.Root,
		runs:           map[string]*chatRun{},
		queues:         map[string][]telegram.Update{},
		gen:            map[string]int{},
		idleTimers:     map[string]*time.Timer{},
		batchTimers:    map[string]*time.Timer{},
		batchSeq:       map[string]int{},
		pendingBatches: map[string][]telegram.Update{},
		engine: &agent.Engine{
			Client:    cfg.LLM,
			Model:     cfg.Model,
			Registry:  cfg.Registry,
			Workspace: ws,
			Provider:  cfg.Provider,
		},
	}
	if t, ok := cfg.LLM.(transcriber); ok {
		a.speech = t
	}
	return a
}

func resolvePrimaryChat(groupID, primaryUser int64, allowed map[int64]struct{}) int64 {
	if groupID != 0 {
		return groupID
	}
	if primaryUser != 0 {
		return primaryUser
	}
	if len(allowed) == 1 {
		for id := range allowed {
			return id
		}
	}
	return 0
}

func loadState(path string) (*agent.State, error) {
	s := &agent.State{Threads: map[string]agent.Thread{}}
	if _, err := workspace.LoadJSON(path, s); err != nil {
		return nil, err
	}
	if s.Threads == nil {
		s.Threads = map[string]agent.Thread{}
	}
	return s, nil
}

func (a *app) saveStateLocked() error {
	return workspace.SaveJSON(a.layout.State, a.state)
}

func (a *app) offset() int64 {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.state.Offset
}

func (a *app) busyCount() int {
	a.mu.Lock()
	defer a.mu.Unlock()
	return len(a.runs)
}

func (a *app) stillCurrent(chatKey string, gen int) bool {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.gen[chatKey] == gen
}

func (a *app) acceptUpdate(u telegram.Update) {
	chatID, reply := a.routeUpdate(u)
	if reply != "" {
		_ = a.bot.SendMessage(chatID, reply)
	}
}

func (a *app) routeUpdate(u telegram.Update) (int64, string) {
	a.mu.Lock()
	defer a.mu.Unlock()

	if !a.advanceOffsetLocked(u.UpdateID) || u.Message == nil {
		return 0, ""
	}
	msg := u.Message
	if !a.allowedMessage(msg) {
		logRejectedUpdate(msg)
		return msg.Chat.ID, "This bot is private."
	}
	if isEmptyUpdate(msg) {
		return 0, ""
	}
	chatKey := strconv.FormatInt(msg.Chat.ID, 10)
	if handled, reply := a.handleImmediateCommandLocked(chatKey, msg); handled {
		return msg.Chat.ID, reply
	}
	return a.enqueueOrLaunchLocked(chatKey, u)
}

func (a *app) advanceOffsetLocked(updateID int64) bool {
	if updateID < a.state.Offset {
		return false
	}
	prev := a.state.Offset
	a.state.Offset = updateID + 1
	if err := a.saveStateLocked(); err != nil {
		a.state.Offset = prev
		slog.Error("save state", "err", err.Error())
		return false
	}
	return true
}

func (a *app) handleImmediateCommandLocked(chatKey string, msg *telegram.Message) (bool, string) {
	switch telegram.Command(telegram.Text(msg)) {
	case "cancel":
		return true, a.cancelReplyLocked(chatKey)
	case "reset":
		a.resetChatLocked(chatKey)
		return true, "Conversation cleared."
	case "memory":
		if a.startMemoryPassLocked(msg.Chat.ID, time.Now()) {
			return true, "Updating memory."
		}
		return true, "Memory update is already running."
	default:
		return false, ""
	}
}

func (a *app) cancelReplyLocked(chatKey string) string {
	wasBusy, hadPending := a.cancelChatLocked(chatKey)
	if wasBusy {
		return ""
	}
	if hadPending {
		return "Cancelled."
	}
	return "Nothing is running."
}

func (a *app) enqueueOrLaunchLocked(chatKey string, u telegram.Update) (int64, string) {
	a.stopIdleTimerLocked(chatKey)
	if run, busy := a.runs[chatKey]; busy {
		if run.preemptible {
			run.cancel()
		}
		q := a.queues[chatKey]
		if len(q) >= maxQueuedPerChat {
			return u.Message.Chat.ID, "Still working on an earlier message, and the queue is full. Send /cancel to stop it."
		}
		a.queues[chatKey] = append(q, u)
		return 0, ""
	}
	if inboundBatchDelay > 0 && telegram.Command(telegram.Text(u.Message)) == "" {
		a.bufferInboundLocked(chatKey, u)
		return 0, ""
	}
	a.flushBatchOrLaunchLocked(chatKey, u)
	return 0, ""
}

func (a *app) bufferInboundLocked(chatKey string, u telegram.Update) {
	a.pendingBatches[chatKey] = append(a.pendingBatches[chatKey], u)
	a.stopBatchTimerLocked(chatKey)
	a.batchSeq[chatKey]++
	gen, seq := a.gen[chatKey], a.batchSeq[chatKey]
	a.batchTimers[chatKey] = time.AfterFunc(inboundBatchDelay, func() {
		a.flushInboundBatch(chatKey, gen, seq)
	})
}

func (a *app) flushBatchOrLaunchLocked(chatKey string, u telegram.Update) {
	a.stopBatchTimerLocked(chatKey)
	a.batchSeq[chatKey]++
	if prior := a.pendingBatches[chatKey]; len(prior) > 0 {
		delete(a.pendingBatches, chatKey)
		a.queues[chatKey] = append(a.queues[chatKey], u)
		a.launchUserBatchLocked(chatKey, prior)
		return
	}
	a.launchUserBatchLocked(chatKey, []telegram.Update{u})
}

func (a *app) flushInboundBatch(chatKey string, gen, seq int) {
	a.mu.Lock()
	defer a.mu.Unlock()

	if a.batchSeq[chatKey] != seq {
		return
	}
	delete(a.batchTimers, chatKey)
	if a.root.Err() != nil || a.gen[chatKey] != gen {
		delete(a.pendingBatches, chatKey)
		return
	}
	batch := a.pendingBatches[chatKey]
	delete(a.pendingBatches, chatKey)
	if len(batch) == 0 {
		return
	}
	if _, busy := a.runs[chatKey]; busy {
		a.queues[chatKey] = append(a.queues[chatKey], batch...)
		return
	}
	a.launchUserBatchLocked(chatKey, batch)
}

func (a *app) chatBusyLocked(chatKey string) bool {
	if _, busy := a.runs[chatKey]; busy {
		return true
	}
	return len(a.pendingBatches[chatKey]) > 0
}

func (a *app) stopBatchTimerLocked(chatKey string) {
	if t, ok := a.batchTimers[chatKey]; ok {
		t.Stop()
		delete(a.batchTimers, chatKey)
	}
}

func (a *app) allowedMessage(msg *telegram.Message) bool {
	if msg.From == nil {
		return false
	}
	if _, ok := a.allowed[msg.From.ID]; !ok {
		return false
	}
	switch msg.Chat.Type {
	case "private":
		return true
	case "group", "supergroup":
		return a.groupID != 0 && msg.Chat.ID == a.groupID
	default:
		return false
	}
}

func isEmptyUpdate(msg *telegram.Message) bool {
	att := telegram.ClassifyAttachment(msg, workspace.MaxImageBytes)
	return strings.TrimSpace(telegram.Text(msg)) == "" && att.Kind == telegram.AttachmentNone
}

func logRejectedUpdate(msg *telegram.Message) {
	var userID int64
	if msg.From != nil {
		userID = msg.From.ID
	}
	slog.Info("rejected update", "user_id", userID, "chat_id", msg.Chat.ID, "chat_type", msg.Chat.Type)
}

func (a *app) cancelChatLocked(chatKey string) (wasBusy, hadPending bool) {
	a.stopBatchTimerLocked(chatKey)
	a.batchSeq[chatKey]++
	if len(a.pendingBatches[chatKey]) > 0 {
		delete(a.pendingBatches, chatKey)
		hadPending = true
	}
	if run, busy := a.runs[chatKey]; busy {
		run.cancel()
		wasBusy = true
	}
	delete(a.queues, chatKey)
	if a.state.Threads != nil {
		thread := a.state.Threads[chatKey]
		if thread.Pending != nil {
			thread.Pending = nil
			a.state.Threads[chatKey] = thread
			hadPending = true
			_ = a.saveStateLocked()
		}
	}
	return wasBusy, hadPending
}

func (a *app) resetChatLocked(chatKey string) {
	a.gen[chatKey]++
	a.stopIdleTimerLocked(chatKey)
	a.stopBatchTimerLocked(chatKey)
	delete(a.pendingBatches, chatKey)
	if run, ok := a.runs[chatKey]; ok {
		run.cancel()
		delete(a.runs, chatKey)
	}
	delete(a.queues, chatKey)
	if a.state.Threads == nil {
		a.state.Threads = map[string]agent.Thread{}
	}
	a.state.Threads[chatKey] = agent.Thread{Msgs: []agent.Message{}}
	_ = a.saveStateLocked()
}

func (a *app) stopIdleTimerLocked(chatKey string) {
	if t, ok := a.idleTimers[chatKey]; ok {
		t.Stop()
		delete(a.idleTimers, chatKey)
	}
}

func (a *app) startRunLocked(chatKey string, preemptible bool, fn func(ctx context.Context, gen int)) {
	ctx, cancel := context.WithCancel(a.root)
	gen := a.gen[chatKey]
	a.runs[chatKey] = &chatRun{cancel: cancel, gen: gen, preemptible: preemptible}
	a.wg.Add(1)
	go func() {
		defer a.wg.Done()
		defer cancel()
		fn(ctx, gen)
		a.finishRunAndDrain(chatKey, gen)
	}()
}

func (a *app) finishRunAndDrain(chatKey string, gen int) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if cur, ok := a.runs[chatKey]; ok && cur.gen == gen {
		delete(a.runs, chatKey)
	}
	if a.gen[chatKey] != gen {
		return
	}
	q := a.queues[chatKey]
	if len(q) == 0 {
		delete(a.queues, chatKey)
		return
	}
	batch, rest := takeNextBatch(q)
	if len(rest) == 0 {
		delete(a.queues, chatKey)
	} else {
		a.queues[chatKey] = rest
	}
	a.launchUserBatchLocked(chatKey, batch)
}

// takeNextBatch pops either a single slash command or all leading non-command
// updates so queued bursts/albums are answered together in one turn.
func takeNextBatch(q []telegram.Update) (batch, rest []telegram.Update) {
	if telegram.Command(telegram.Text(q[0].Message)) != "" {
		return q[:1], q[1:]
	}
	cut := 1
	for cut < len(q) && telegram.Command(telegram.Text(q[cut].Message)) == "" {
		cut++
	}
	return q[:cut], q[cut:]
}

func (a *app) launchUserBatchLocked(chatKey string, batch []telegram.Update) {
	a.startRunLocked(chatKey, false, func(ctx context.Context, gen int) {
		a.runUserBatchTurn(ctx, chatKey, gen, batch)
	})
}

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

func (a *app) ingestBatch(ctx context.Context, chatID int64, batch []telegram.Update) ([]agent.Message, bool) {
	msgs := make([]agent.Message, 0, len(batch))
	for _, u := range batch {
		in, err := a.ingestInbound(ctx, u.Message)
		if err != nil {
			a.sendInboundError(chatID, err)
			continue
		}
		if strings.TrimSpace(in.Text) == "" && in.File.Rel == "" {
			continue
		}
		msgs = append(msgs, buildUserMsg(u.Message, in))
	}
	return msgs, len(msgs) > 0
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

func (a *app) sendInboundError(chatID int64, err error) {
	switch {
	case errors.Is(err, context.Canceled):
		_ = a.bot.SendMessage(chatID, "Cancelled.")
	case errors.Is(err, errImageTooLarge):
		_ = a.bot.SendMessage(chatID, "That image is too large. Send it as a photo instead of a file.")
	case errors.Is(err, errPhotoTooLarge):
		_ = a.bot.SendMessage(chatID, "That photo is too large for me to view.")
	case errors.Is(err, errFileTooLarge):
		_ = a.bot.SendMessage(chatID, "That file is too large.")
	case errors.Is(err, errUnheard):
		_ = a.bot.SendMessage(chatID, "I couldn't hear that voice note.")
	default:
		slog.Error("save attachment", "err", err.Error())
		_ = a.bot.SendMessage(chatID, "I couldn't save that file.")
	}
}

func (a *app) recordUserMessages(chatKey string, gen int, msgs []agent.Message) (agent.Thread, bool, error) {
	a.mu.Lock()
	defer a.mu.Unlock()

	if a.gen[chatKey] != gen {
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
	outcome, err := engine.RunTurn(turnCtx, snapshot, env, a.workspace.LoadPersona(), a.workspace.LoadMemory())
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
	if a.gen[chatKey] != gen {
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
	if a.gen[chatKey] != gen {
		return nil, false
	}
	p := a.state.Thread(chatKey).Pending
	return p, p != nil
}

func (a *app) commitConfirm(chatKey string, gen int, out string) bool {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.gen[chatKey] != gen {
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

// --- Inbound media ingestion (cleanly dispatched by telegram.ClassifyAttachment) ---

type savedFile struct {
	Rel  string
	Name string
	MIME string
	Size int64
}

type inboundInput struct {
	Text  string
	Voice bool
	File  savedFile
}

func (a *app) ingestInbound(ctx context.Context, msg *telegram.Message) (inboundInput, error) {
	caption := strings.TrimSpace(telegram.Text(msg))
	att := telegram.ClassifyAttachment(msg, workspace.MaxImageBytes)
	switch att.Kind {
	case telegram.AttachmentNone:
		return inboundInput{Text: caption}, nil
	case telegram.AttachmentVoice:
		text, err := a.transcribeVoice(ctx, msg.MessageID, att, caption)
		return inboundInput{Text: text, Voice: true}, err
	case telegram.AttachmentPhoto, telegram.AttachmentImageDoc:
		saved, err := a.saveInboundFile(ctx, msg.MessageID, att, workspace.MaxImageBytes)
		return inboundInput{Text: caption, File: saved}, err
	default:
		saved, err := a.saveInboundFile(ctx, msg.MessageID, att, workspace.MaxOutboundBytes)
		return inboundInput{Text: caption, File: saved}, err
	}
}

func (a *app) transcribeVoice(ctx context.Context, msgID int, att telegram.InboundAttachment, caption string) (string, error) {
	if a.speech == nil {
		return "", errUnheard
	}
	if att.Size > workspace.MaxOutboundBytes {
		return "", errFileTooLarge
	}
	dest, err := a.downloadToInbox(ctx, msgID, att, workspace.MaxOutboundBytes)
	if err != nil {
		return "", err
	}
	defer func() { _ = os.Remove(dest) }()

	audio, err := os.ReadFile(dest)
	if err != nil {
		return "", err
	}
	transcript, err := a.speech.Transcribe(ctx, audio, "ogg")
	if err != nil {
		slog.Error("transcribe voice", "err", err.Error())
		return "", errUnheard
	}
	transcript = strings.TrimSpace(transcript)
	if transcript == "" {
		return "", errUnheard
	}
	if caption == "" {
		return transcript, nil
	}
	return caption + "\n" + transcript, nil
}

func (a *app) saveInboundFile(ctx context.Context, msgID int, att telegram.InboundAttachment, limit int64) (savedFile, error) {
	if err := validateInboundSize(att, limit); err != nil {
		return savedFile{}, err
	}
	dest, err := a.downloadToInbox(ctx, msgID, att, limit)
	if err != nil {
		return savedFile{}, mapDownloadSizeErr(att, err)
	}
	return buildSavedFile(dest, att), nil
}

func validateInboundSize(att telegram.InboundAttachment, limit int64) error {
	if att.TooBig {
		return errPhotoTooLarge
	}
	if att.Size > workspace.MaxOutboundBytes {
		return errFileTooLarge
	}
	if att.Kind == telegram.AttachmentImageDoc && att.Size > limit {
		return errImageTooLarge
	}
	return nil
}

func mapDownloadSizeErr(att telegram.InboundAttachment, err error) error {
	if err.Error() != "file is too large" {
		return err
	}
	switch att.Kind {
	case telegram.AttachmentImageDoc:
		return errImageTooLarge
	case telegram.AttachmentPhoto:
		return errPhotoTooLarge
	default:
		return errFileTooLarge
	}
}

func (a *app) downloadToInbox(ctx context.Context, msgID int, att telegram.InboundAttachment, limit int64) (string, error) {
	if err := a.layout.EnsureDirs(); err != nil {
		return "", err
	}
	dest := filepath.Join(a.layout.Inbox, workspace.InboundName(msgID, att.Name))
	if err := a.bot.DownloadFile(ctx, att.FileID, dest, limit); err != nil {
		return "", err
	}
	return dest, nil
}

func buildSavedFile(dest string, att telegram.InboundAttachment) savedFile {
	name := filepath.Base(dest)
	saved := savedFile{Rel: "inbox/" + name, Name: name}
	if fi, err := os.Stat(dest); err == nil {
		saved.Size = fi.Size()
	}
	if mime, ok := workspace.SniffImage(dest); ok {
		saved.MIME = mime
		return saved
	}
	if !strings.HasPrefix(strings.ToLower(att.MimeType), "image/") {
		saved.MIME = att.MimeType
	}
	return saved
}

func buildUserMsg(m *telegram.Message, in inboundInput) agent.Message {
	msg := agent.Message{
		Role:       agent.RoleUser,
		Content:    in.Text,
		Voice:      in.Voice,
		Sender:     telegram.SenderLabel(m),
		ChatID:     m.Chat.ID,
		MessageID:  m.MessageID,
		Time:       time.Unix(m.Date, 0).In(agent.LoadTimezone()).Format(time.RFC3339),
		AttachRel:  in.File.Rel,
		AttachMIME: in.File.MIME,
		AttachName: in.File.Name,
		AttachSize: in.File.Size,
	}
	if workspace.IsViewableImageMIME(in.File.MIME) {
		msg.ImageRel = in.File.Rel
	}
	if m.From != nil {
		msg.SenderID = m.From.ID
	}
	if id, sender, quote, ok := telegram.ReplyQuote(m, replyQuoteRunes); ok {
		msg.ReplyToID = id
		msg.ReplyToSender = sender
		msg.ReplyToText = quote
	}
	return msg
}

func appendAndCap(msgs []agent.Message, added ...agent.Message) []agent.Message {
	return agent.TrimToTokenLimit(append(msgs, added...), agent.MaxTranscriptTokens)
}

func (a *app) waitShutdown() {
	a.mu.Lock()
	for k := range a.idleTimers {
		a.stopIdleTimerLocked(k)
	}
	for k := range a.batchTimers {
		a.stopBatchTimerLocked(k)
	}
	a.mu.Unlock()

	done := make(chan struct{})
	go func() {
		a.wg.Wait()
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(shutdownWait):
		slog.Warn("shutdown timed out with active work", "busy", a.busyCount())
	}
}

func logModelErr(err error) {
	slog.Error("model error", "err", err.Error())
}

func parseUserID(s string) (int64, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return 0, errors.New("set it to your numeric Telegram user id")
	}
	id, err := strconv.ParseInt(s, 10, 64)
	if err != nil || id <= 0 {
		return 0, errors.New("must be a positive integer")
	}
	return id, nil
}

func parseUserIDs(s string) (map[int64]struct{}, error) {
	out := map[int64]struct{}{}
	for part := range strings.SplitSeq(s, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		id, err := parseUserID(part)
		if err != nil {
			return nil, err
		}
		out[id] = struct{}{}
	}
	if len(out) == 0 {
		return nil, errors.New("set it to your numeric Telegram user id")
	}
	return out, nil
}

func firstUserID(s string) int64 {
	for part := range strings.SplitSeq(s, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		if id, err := parseUserID(part); err == nil && id > 0 {
			return id
		}
	}
	return 0
}

func parseGroupID(s string) (int64, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return 0, nil
	}
	id, err := strconv.ParseInt(s, 10, 64)
	if err != nil || id >= 0 {
		return 0, errors.New("must be the negative group chat id")
	}
	return id, nil
}

// defaultProviderOrder prefers cache-friendly, fp8-first OpenRouter slugs so
// consecutive turns stay sticky to one upstream provider without sacrificing
// model quality or cache-read pricing.
var defaultProviderOrder = []string{"cohere", "deepinfra", "deepseek", "fireworks", "relace"}

func parseProviderConfig(raw string) *openrouter.ProviderConfig {
	raw = strings.TrimSpace(raw)
	if strings.EqualFold(raw, "auto") || strings.EqualFold(raw, "none") {
		return nil
	}
	allow := true
	if raw == "" {
		return &openrouter.ProviderConfig{
			Order:          slices.Clone(defaultProviderOrder),
			AllowFallbacks: &allow,
		}
	}
	var order []string
	for part := range strings.SplitSeq(raw, ",") {
		if p := strings.TrimSpace(part); p != "" {
			order = append(order, p)
		}
	}
	if len(order) == 0 {
		return nil
	}
	return &openrouter.ProviderConfig{Order: order, AllowFallbacks: &allow}
}
