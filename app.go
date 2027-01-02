package main

import (
	"context"
	"log/slog"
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
	maxQueuedPerChat            = 4
	replyQuoteRunes             = 240
	shutdownWait                = 8 * time.Second
	defaultIdleConsolidateDelay = 4 * time.Minute
	defaultInboundBatchDelay    = 1500 * time.Millisecond
)

const helpText = `Send a message, a photo, or a voice note. I can answer, use tools, and send files back.

/cancel stops the current task
/reset clears this conversation
/confirm runs an action that asked for confirmation
/heartbeat runs a heartbeat check on demand
/memory runs a deep memory update now
/thinking turns the live view of my thinking off or on (only you see it)`

type chatRun struct {
	cancel      context.CancelFunc
	gen         int
	preemptible bool
}

// chatSlot holds all per-chat runtime coordination state under app.mu so
// cancellation, reset, batching, and idle consolidation cannot drift out of sync.
//
// Invariants (all fields accessed only while holding app.mu):
//   - At most one goroutine (run) executes per chatKey at a time.
//   - gen increments on /reset; every async callback and commit path compares
//     its captured gen against slot.gen so an in-flight turn from before /reset
//     never writes into or delivers to the cleared thread.
//   - batchSeq increments whenever pending is cleared or re-armed; flushInboundBatch
//     checks slot.batchSeq == seq so a timer callback that raced with a newer
//     message or /cancel exits without touching the newer timer handle.
type chatSlot struct {
	gen            int
	run            *chatRun
	queue          []telegram.Update
	pending        []telegram.Update
	batchTimer     *time.Timer
	batchSeq       int
	idleTimer      *time.Timer
	lastReminderAt time.Time
	dailyFired     map[string]string // dailyKey -> YYYY-MM-DD last completed
}

func (s *chatSlot) busy() bool {
	return s.run != nil || len(s.pending) > 0
}

func (s *chatSlot) stopIdleTimer() {
	if s.idleTimer != nil {
		s.idleTimer.Stop()
		s.idleTimer = nil
	}
}

func (s *chatSlot) stopBatchTimer() {
	if s.batchTimer != nil {
		s.batchTimer.Stop()
		s.batchTimer = nil
	}
}

func (s *chatSlot) clearPending() bool {
	s.stopBatchTimer()
	s.batchSeq++
	had := len(s.pending) > 0
	s.pending = nil
	return had
}

func (s *chatSlot) cancel() (wasBusy, hadPending bool) {
	hadPending = s.clearPending()
	if s.run != nil {
		s.run.cancel()
		wasBusy = true
	}
	s.queue = nil
	return wasBusy, hadPending
}

func (s *chatSlot) reset() {
	s.gen++
	s.stopIdleTimer()
	s.clearPending()
	if s.run != nil {
		s.run.cancel()
		s.run = nil
	}
	s.queue = nil
}

// appConfig groups dependencies required to construct an app. Zero durations
// for IdleDelay or BatchDelay select defaults; negative values disable them.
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
	IdleDelay   time.Duration
	BatchDelay  time.Duration
}

// app coordinates Telegram updates, per-chat serialization, inbound media
// ingestion, and scheduled background passes.
//
// Locking rule: app.mu protects state, chats, tidyRunning, and the scheduler
// cooldown timestamps. Network I/O (Telegram API, OpenRouter completions, file
// downloads) NEVER runs while holding app.mu; turns snapshot thread data under
// the lock, run unlocked, and re-acquire app.mu (verifying slot.gen) to commit.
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
	idleDelay            time.Duration
	batchDelay           time.Duration
	tidyRunning          bool
	lastHeartbeatAttempt time.Time
	lastTidyAttempt      time.Time
	chats                map[string]*chatSlot
	wg                   sync.WaitGroup
}

func newApp(cfg appConfig) *app {
	ws := cfg.Workspace
	if ws == nil {
		ws = workspace.New(cfg.Layout)
	}
	a := &app{
		bot:           cfg.Bot,
		llm:           cfg.LLM,
		model:         cfg.Model,
		layout:        cfg.Layout,
		workspace:     ws,
		registry:      cfg.Registry,
		allowed:       cfg.Allowed,
		groupID:       cfg.GroupID,
		primaryChatID: resolvePrimaryChat(cfg.GroupID, cfg.PrimaryUser, cfg.Allowed),
		state:         cfg.State,
		root:          cfg.Root,
		idleDelay:     resolveDelay(cfg.IdleDelay, defaultIdleConsolidateDelay),
		batchDelay:    resolveDelay(cfg.BatchDelay, defaultInboundBatchDelay),
		chats:         map[string]*chatSlot{},
		engine: &agent.Engine{
			Client:    cfg.LLM,
			Model:     cfg.Model,
			Registry:  cfg.Registry,
			Workspace: ws,
			Provider:  cfg.Provider,
			HasGroup:  cfg.GroupID != 0,
		},
	}
	if t, ok := cfg.LLM.(transcriber); ok {
		a.speech = t
	}
	return a
}

func resolveDelay(v, fallback time.Duration) time.Duration {
	if v < 0 {
		return 0
	}
	if v == 0 {
		return fallback
	}
	return v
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

func (a *app) slotLocked(chatKey string) *chatSlot {
	s, ok := a.chats[chatKey]
	if !ok {
		s = &chatSlot{}
		a.chats[chatKey] = s
	}
	return s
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
	n := 0
	for _, s := range a.chats {
		if s.run != nil {
			n++
		}
	}
	return n
}

func (a *app) stillCurrent(chatKey string, gen int) bool {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.slotLocked(chatKey).gen == gen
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

// advanceOffsetLocked persists the Telegram update offset before launching any
// work for updateID. Committing the offset first guarantees at-most-once
// dispatch across process restarts (a crash mid-turn will not replay the same
// message in a loop); if saving state.json fails, the previous offset is
// restored and the update is skipped so Telegram can redeliver it on the next poll.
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
	case "thinking":
		return true, a.toggleThinkingLocked(msg.From.ID)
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

// enqueueOrLaunchLocked routes a non-immediate update through three paths:
//  1. Chat already running: preempt if the active run is a low-priority
//     heartbeat, then append to slot.queue (bounded by maxQueuedPerChat).
//  2. Idle chat + ordinary message with batchDelay > 0: buffer in slot.pending
//     so rapid-fire messages and multi-photo albums coalesce into one turn.
//  3. Slash command (or batchDelay == 0): flush any buffered batch first (with
//     this command queued behind it to preserve arrival order) or launch now.
func (a *app) enqueueOrLaunchLocked(chatKey string, u telegram.Update) (int64, string) {
	slot := a.slotLocked(chatKey)
	slot.stopIdleTimer()
	if slot.run != nil {
		if slot.run.preemptible {
			slot.run.cancel()
		}
		if len(slot.queue) >= maxQueuedPerChat {
			return u.Message.Chat.ID, "Still working on an earlier message, and the queue is full. Send /cancel to stop it."
		}
		slot.queue = append(slot.queue, u)
		return 0, ""
	}
	if a.batchDelay > 0 && telegram.Command(telegram.Text(u.Message)) == "" {
		a.bufferInboundLocked(chatKey, slot, u)
		return 0, ""
	}
	a.flushBatchOrLaunchLocked(chatKey, slot, u)
	return 0, ""
}

func (a *app) bufferInboundLocked(chatKey string, slot *chatSlot, u telegram.Update) {
	slot.pending = append(slot.pending, u)
	slot.stopBatchTimer()
	slot.batchSeq++
	gen, seq := slot.gen, slot.batchSeq
	slot.batchTimer = time.AfterFunc(a.batchDelay, func() {
		a.flushInboundBatch(chatKey, gen, seq)
	})
}

func (a *app) flushBatchOrLaunchLocked(chatKey string, slot *chatSlot, u telegram.Update) {
	slot.stopBatchTimer()
	slot.batchSeq++
	if prior := slot.pending; len(prior) > 0 {
		slot.pending = nil
		slot.queue = append(slot.queue, u)
		a.launchUserBatchLocked(chatKey, prior)
		return
	}
	a.launchUserBatchLocked(chatKey, []telegram.Update{u})
}

func (a *app) flushInboundBatch(chatKey string, gen, seq int) {
	a.mu.Lock()
	defer a.mu.Unlock()

	slot := a.slotLocked(chatKey)
	if slot.batchSeq != seq {
		return
	}
	slot.batchTimer = nil
	if a.root.Err() != nil || slot.gen != gen {
		slot.pending = nil
		return
	}
	batch := slot.pending
	slot.pending = nil
	if len(batch) == 0 {
		return
	}
	if slot.run != nil {
		slot.queue = append(slot.queue, batch...)
		return
	}
	a.launchUserBatchLocked(chatKey, batch)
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
	wasBusy, hadPending = a.slotLocked(chatKey).cancel()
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
	a.slotLocked(chatKey).reset()
	if a.state.Threads == nil {
		a.state.Threads = map[string]agent.Thread{}
	}
	a.state.Threads[chatKey] = agent.Thread{Msgs: []agent.Message{}}
	_ = a.saveStateLocked()
}

func (a *app) startRunLocked(chatKey string, preemptible bool, fn func(ctx context.Context, gen int)) {
	ctx, cancel := context.WithCancel(a.root)
	slot := a.slotLocked(chatKey)
	gen := slot.gen
	slot.run = &chatRun{cancel: cancel, gen: gen, preemptible: preemptible}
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
	slot := a.slotLocked(chatKey)
	if slot.run != nil && slot.run.gen == gen {
		slot.run = nil
	}
	if slot.gen != gen || len(slot.queue) == 0 {
		return
	}
	batch, rest := takeNextBatch(slot.queue)
	slot.queue = rest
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

func (a *app) waitShutdown() {
	a.mu.Lock()
	for _, slot := range a.chats {
		slot.stopIdleTimer()
		slot.stopBatchTimer()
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
