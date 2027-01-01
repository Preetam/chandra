package main

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/Preetam/chandra/internal/agent"
	"github.com/Preetam/chandra/internal/telegram"
	"github.com/Preetam/chandra/internal/workspace"
)

const (
	scheduleTickInterval = 1 * time.Minute
	backupCheckInterval  = time.Hour
	attemptCooldown      = 10 * time.Minute
	heartbeatMinGap      = 150 * time.Minute
	systemTurnHistoryMax = 24
	systemTurnHistoryAge = 7 * 24 * time.Hour
	systemTurnMaxTokens  = 20_000
)

// isHeartbeatSlot reports whether (hour, minute) in PT falls inside one of
// the scheduled check-in slots: 7:30, 12:00, 15:00, 19:30, or 23:00.
func isHeartbeatSlot(hour, minute int) bool {
	switch hour {
	case 7, 19:
		return minute >= 30
	case 12, 15:
		return true
	case 23:
		return minute < 30
	default:
		return false
	}
}

// isNightlyTidySlot reports the 2:30 AM PT maintenance window.
func isNightlyTidySlot(hour, minute int) bool {
	return hour == 2 && minute >= 30
}

func withinCooldown(last, now time.Time, d time.Duration) bool {
	return !last.IsZero() && now.Sub(last) < d
}

func (a *app) runScheduleLoop(ctx context.Context) {
	ticker := time.NewTicker(scheduleTickInterval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			a.checkScheduleAt(time.Now().In(agent.LoadTimezone()))
		}
	}
}

// checkScheduleAt evaluates all background triggers on each 1-minute tick:
//  1. 2:30 AM PT cross-chat memory tidy (runs independently of chat slots).
//  2. Due user reminders in notes/reminders.md (takes priority over heartbeats
//     so a timed ping is never blocked behind a scheduled check-in).
//  3. Scheduled heartbeat check-in slots (7:30, 12:00, 15:00, 19:30, 23:00 PT).
//
// Attempt timestamps (lastReminderAt, lastHeartbeatAttempt, lastTidyAttempt)
// enforce a 10-minute in-memory cooldown so an upstream outage cannot trigger
// a retry storm every 60 seconds, while persisted timestamps (LastHeartbeatAt,
// LastTidyAt) are written only on success so a preempted run still gets to retry.
func (a *app) checkScheduleAt(now time.Time) {
	if isNightlyTidySlot(now.Hour(), now.Minute()) {
		a.checkNightlyTidyAt(now)
	}
	if a.checkDueRemindersAt(now) {
		return
	}
	if isHeartbeatSlot(now.Hour(), now.Minute()) {
		a.checkHeartbeatAt(now)
	}
}

func (a *app) checkHeartbeatAt(now time.Time) {
	a.mu.Lock()
	defer a.mu.Unlock()

	if a.primaryChatID == 0 || heartbeatRanRecently(a.state.LastHeartbeatAt, now) {
		return
	}
	if withinCooldown(a.lastHeartbeatAttempt, now, attemptCooldown) {
		return
	}
	chatKey := strconv.FormatInt(a.primaryChatID, 10)
	if a.slotLocked(chatKey).busy() {
		return
	}
	a.lastHeartbeatAttempt = now
	chatID := a.primaryChatID
	a.startRunLocked(chatKey, true, func(ctx context.Context, gen int) {
		a.runHeartbeatTurn(ctx, chatKey, chatID, gen, now)
	})
}

func heartbeatRanRecently(lastAt int64, now time.Time) bool {
	if lastAt <= 0 {
		return false
	}
	last := time.Unix(lastAt, 0).In(now.Location())
	sameHour := last.Year() == now.Year() && last.YearDay() == now.YearDay() && last.Hour() == now.Hour()
	return sameHour || now.Sub(last) < heartbeatMinGap
}

func (a *app) checkDueRemindersAt(now time.Time) bool {
	due := dueReminders(a.layout.RemindersMD, now, a.primaryChatID)

	// A private chat's own reminders can only ever fire in that chat.
	for id := range a.allowed {
		path := filepath.Join(a.layout.Root, filepath.FromSlash(privateReminders(id)))
		for _, r := range dueReminders(path, now, id) {
			r.chatID = id
			due = append(due, r)
		}
	}

	if len(due) == 0 {
		return false
	}
	a.mu.Lock()
	defer a.mu.Unlock()

	triggeredPrimary := false
	today := now.Format("2006-01-02")
	for _, r := range due {
		if !a.launchReminderLocked(r, now, today) {
			continue
		}
		if r.chatID == a.primaryChatID {
			triggeredPrimary = true
		}
	}
	return triggeredPrimary
}

func (a *app) launchReminderLocked(r dueReminder, now time.Time, today string) bool {
	if !a.allowedChatID(r.chatID) {
		return false
	}
	chatKey := strconv.FormatInt(r.chatID, 10)
	slot := a.slotLocked(chatKey)
	if r.dailyKey != "" && slot.dailyFired[r.dailyKey] == today {
		return false
	}
	if withinCooldown(slot.lastReminderAt, now, attemptCooldown) || slot.busy() {
		return false
	}
	slot.lastReminderAt = now
	chatID, dailyKey := r.chatID, r.dailyKey
	a.startRunLocked(chatKey, false, func(ctx context.Context, gen int) {
		a.runReminderTurn(ctx, chatKey, chatID, gen, now, dailyKey)
	})
	return true
}

// allowedChatID ensures reminder lines with chat:<id> can only target an
// authorized private user chat or the configured shared group.
func (a *app) allowedChatID(chatID int64) bool {
	if chatID == 0 {
		return false
	}
	if a.groupID != 0 && chatID == a.groupID {
		return true
	}
	_, ok := a.allowed[chatID]
	return ok
}

func (a *app) checkNightlyTidyAt(now time.Time) {
	a.mu.Lock()
	defer a.mu.Unlock()

	if a.primaryChatID == 0 || a.tidyRunning || sameCalendarDay(a.state.LastTidyAt, now) {
		return
	}
	if withinCooldown(a.lastTidyAttempt, now, attemptCooldown) {
		return
	}
	a.lastTidyAttempt = now
	a.startMemoryPassLocked(a.primaryChatID, now)
}

func sameCalendarDay(unix int64, now time.Time) bool {
	if unix <= 0 {
		return false
	}
	last := time.Unix(unix, 0).In(now.Location())
	return last.Year() == now.Year() && last.YearDay() == now.YearDay()
}

func (a *app) startMemoryPassLocked(chatID int64, now time.Time) bool {
	if a.tidyRunning {
		return false
	}
	a.tidyRunning = true
	digest := digestThreads(visibleThreads(a.state.Threads, chatID), now)
	a.wg.Add(1)
	go func() {
		defer a.wg.Done()
		defer func() {
			a.mu.Lock()
			a.tidyRunning = false
			a.mu.Unlock()
		}()
		a.runNightlyTidyTurn(a.root, chatID, now, digest)
	}()
	return true
}

func (a *app) runNightlyTidyTurn(ctx context.Context, chatID int64, now time.Time, digest string) {
	a.backupStandingAt(now)

	turnCtx, cancel := context.WithTimeout(ctx, agent.NightlyTidyTimeout)
	defer cancel()

	snapshot := agent.Thread{Msgs: []agent.Message{{
		Role:    agent.RoleUser,
		Content: agent.BuildNightlyPrompt(now) + digest,
		Sender:  agent.SenderSystem,
		ChatID:  chatID,
		Time:    now.In(agent.LoadTimezone()).Format(time.RFC3339),
	}}}
	env := agent.InboundEnvelope{Timestamp: now, ChatID: chatID, Sender: agent.SenderSystem, Channel: "nightly_tidy"}
	engine := *a.engine
	engine.ReasoningEffort = agent.EffortMax
	if _, err := engine.RunTurn(turnCtx, snapshot, env, a.workspace.LoadPersona(), a.workspace.LoadMemory()); err != nil {
		if !errors.Is(err, context.Canceled) {
			logModelErr(err)
		}
		return
	}
	a.recordTidyCompleted(now)
	slog.Info("nightly memory consolidation completed")
}

func privateReminders(chatID int64) string {
	return workspace.PrivateDir(chatID) + "/notes/reminders.md"
}

// visibleThreads keeps the chats a memory pass running for chatID may read: the
// group chats and chatID itself. Another private chat's messages stay out, so
// the pass cannot carry them into shared files.
func visibleThreads(threads map[string]agent.Thread, chatID int64) map[string]agent.Thread {
	out := map[string]agent.Thread{}
	for key, thread := range threads {
		if strings.HasPrefix(key, "-") || key == strconv.FormatInt(chatID, 10) {
			out[key] = thread
		}
	}

	return out
}

func (a *app) recordTidyCompleted(now time.Time) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.state.LastTidyAt = now.Unix()
	if err := a.saveStateLocked(); err != nil {
		slog.Error("save nightly tidy state", "err", err.Error())
	}
}

func (a *app) recordHeartbeatCompleted(now time.Time) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.state.LastHeartbeatAt = now.Unix()
	if err := a.saveStateLocked(); err != nil {
		slog.Error("save heartbeat state", "err", err.Error())
	}
}

// scheduleIdleConsolidation arms (or resets) a timer to consolidate chatKey's
// full warm-cached transcript into MEMORY.md / notes/ after idleDelay of silence.
func (a *app) scheduleIdleConsolidation(chatKey string, chatID int64, gen int) {
	if a.idleDelay <= 0 {
		return
	}
	a.mu.Lock()
	defer a.mu.Unlock()

	slot := a.slotLocked(chatKey)
	if a.root.Err() != nil || slot.gen != gen {
		return
	}
	slot.stopIdleTimer()
	slot.idleTimer = time.AfterFunc(a.idleDelay, func() {
		a.triggerIdleConsolidation(chatKey, chatID, gen)
	})
}

func (a *app) triggerIdleConsolidation(chatKey string, chatID int64, gen int) {
	a.mu.Lock()
	defer a.mu.Unlock()

	slot := a.slotLocked(chatKey)
	slot.idleTimer = nil
	if a.root.Err() != nil || slot.gen != gen || slot.busy() {
		return
	}
	a.startRunLocked(chatKey, false, func(ctx context.Context, runGen int) {
		a.runIdleConsolidationTurn(ctx, chatKey, chatID, runGen, time.Now().In(agent.LoadTimezone()))
	})
}

// runIdleConsolidationTurn runs silent max-reasoning memory maintenance directly
// on top of chatKey's full transcript so the provider's prompt prefix cache stays
// hot. Nothing is appended to state.json or sent to Telegram.
func (a *app) runIdleConsolidationTurn(ctx context.Context, chatKey string, chatID int64, gen int, now time.Time) {
	a.backupStandingAt(now)

	snapshot, ok := a.fullThreadSnapshot(chatKey, gen)
	if !ok || len(snapshot.Msgs) == 0 {
		return
	}
	turnCtx, cancel := context.WithTimeout(ctx, agent.TurnTimeout)
	defer cancel()

	// A reply can take TurnTimeout, and this pass follows it by idleDelay, so any
	// longer gap between messages had a pass of its own.
	since := agent.LastChatStart(snapshot.Msgs, agent.TurnTimeout+a.idleDelay)

	snapshot.Msgs = append(snapshot.Msgs, agent.Message{
		Role:    agent.RoleUser,
		Content: agent.BuildIdleConsolidationPrompt(now, since),
		Sender:  agent.SenderSystem,
		ChatID:  chatID,
		Time:    now.In(agent.LoadTimezone()).Format(time.RFC3339),
	})
	env := agent.InboundEnvelope{Timestamp: now, ChatID: chatID, Sender: agent.SenderSystem, Channel: "idle_tidy"}
	engine := *a.engine
	engine.ReasoningEffort = agent.EffortMax
	if _, err := engine.RunTurn(turnCtx, snapshot, env, a.workspace.LoadPersona(), a.workspace.LoadMemory()); err != nil {
		if !errors.Is(err, context.Canceled) {
			logModelErr(err)
		}
		return
	}
	slog.Info("post-chat memory consolidation completed", "chat_id", chatID)
}

func (a *app) fullThreadSnapshot(chatKey string, gen int) (agent.Thread, bool) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.slotLocked(chatKey).gen != gen {
		return agent.Thread{}, false
	}
	t := a.state.Thread(chatKey)
	t.Msgs = slices.Clone(t.Msgs)
	return t, true
}

func (a *app) runManualHeartbeat(ctx context.Context, chatKey string, gen int, u telegram.Update) {
	now := time.Now().In(agent.LoadTimezone())
	a.runHeartbeatTurn(ctx, chatKey, u.Message.Chat.ID, gen, now)
}

func (a *app) runHeartbeatTurn(ctx context.Context, chatKey string, chatID int64, gen int, now time.Time) {
	hb := loadOptionalText(a.layout.HeartbeatMD)
	if a.runSystemTurn(ctx, systemTurn{
		chatKey:       chatKey,
		chatID:        chatID,
		gen:           gen,
		now:           now,
		channel:       "heartbeat",
		prompt:        agent.BuildHeartbeatPrompt(now, hb),
		marker:        agent.HeartbeatMarker(now),
		effort:        agent.EffortMax,
		timeout:       agent.HeartbeatTimeout,
		silentLog:     "heartbeat completed silently",
		compressOK:    true,
		readOnlyTools: true,
	}) {
		a.recordHeartbeatCompleted(now)
	}
}

func (a *app) runReminderTurn(ctx context.Context, chatKey string, chatID int64, gen int, now time.Time, dailyKey string) {
	var reminders string
	for _, rel := range []string{"notes/reminders.md", privateReminders(chatID)} {
		if text := a.workspace.Load(rel); text != "" {
			reminders += "--- " + rel + " ---\n" + text + "\n\n"
		}
	}

	if reminders == "" {
		return
	}
	ok := a.runSystemTurn(ctx, systemTurn{
		chatKey:   chatKey,
		chatID:    chatID,
		gen:       gen,
		now:       now,
		channel:   "reminder",
		prompt:    agent.BuildReminderPrompt(now, chatID, chatID == a.primaryChatID, reminders),
		marker:    fmt.Sprintf("[Reminder] Current time: %s", now.Format("Monday, Jan 02, 2006 15:04 MST")),
		effort:    agent.EffortMax,
		timeout:   agent.TurnTimeout,
		silentLog: "reminder check completed silently",
	})
	if ok && dailyKey != "" {
		a.recordDailyReminderDone(chatKey, dailyKey, now.Format("2006-01-02"))
	}
}

func (a *app) recordDailyReminderDone(chatKey, dailyKey, today string) {
	a.mu.Lock()
	defer a.mu.Unlock()
	slot := a.slotLocked(chatKey)
	if slot.dailyFired == nil {
		slot.dailyFired = map[string]string{}
	}
	slot.dailyFired[dailyKey] = today
}

type systemTurn struct {
	chatKey       string
	chatID        int64
	gen           int
	now           time.Time
	channel       string
	prompt        string
	marker        string
	effort        string
	timeout       time.Duration
	silentLog     string
	compressOK    bool
	readOnlyTools bool
}

// runSystemTurn executes a scheduled heartbeat or due-reminder turn on top of
// a bounded recent window of the primary chat. Silent turns ([[no response]])
// intentionally append nothing to state.json so quiet periods never bloat the
// transcript or feed unanswered check-ins back into future turns.
func (a *app) runSystemTurn(ctx context.Context, st systemTurn) bool {
	snapshot, ok := a.snapshotThread(st.chatKey, st.gen, st.now)
	if !ok {
		return false
	}
	turnCtx, cancel := context.WithTimeout(ctx, st.timeout)
	defer cancel()

	if st.compressOK {
		a.compactIfNeeded(turnCtx, &snapshot)
	}
	sysMsg := agent.Message{
		Role:    agent.RoleUser,
		Content: st.prompt,
		Sender:  agent.SenderSystem,
		ChatID:  st.chatID,
		Time:    st.now.In(agent.LoadTimezone()).Format(time.RFC3339),
	}
	snapshot.Msgs = append(snapshot.Msgs, sysMsg)

	engine := *a.engine
	engine.ReasoningEffort = st.effort
	engine.ReadOnlyTools = st.readOnlyTools
	env := agent.InboundEnvelope{Timestamp: st.now, ChatID: st.chatID, Sender: agent.SenderSystem, Channel: st.channel}
	outcome, err := engine.RunTurn(turnCtx, snapshot, env, a.workspace.LoadPersona(), a.workspace.LoadMemory())
	if err != nil || ctx.Err() != nil {
		if err != nil && !errors.Is(err, context.Canceled) {
			logModelErr(err)
		}
		return false
	}
	if !a.stillCurrent(st.chatKey, st.gen) {
		return false
	}
	if agent.IsNoResponse(outcome.Reply) {
		slog.Info(st.silentLog)
		return true
	}
	sysMsg.Content = st.marker
	if !a.commitSystemTurn(st.chatKey, st.gen, sysMsg, outcome) {
		return false
	}
	a.deliver(ctx, st.chatID, 0, outcome.Reply, outcome.Outbound)
	return true
}

func (a *app) snapshotThread(chatKey string, gen int, now time.Time) (agent.Thread, bool) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.slotLocked(chatKey).gen != gen {
		return agent.Thread{}, false
	}
	t := a.state.Thread(chatKey)
	t.Msgs = slices.Clone(agent.TrimToTokenLimit(
		recentTailFromUser(t.Msgs, now, systemTurnHistoryAge, systemTurnHistoryMax),
		systemTurnMaxTokens,
	))
	return t, true
}

// recentTailFromUser keeps the union of the last minMsgs messages and any
// messages within maxAge of now, starting at a user message boundary. That way
// heartbeats keep a whole week of recent context AND still see unanswered pings
// across quiet gaps without paying to send years of old transcript.
func recentTailFromUser(msgs []agent.Message, now time.Time, maxAge time.Duration, minMsgs int) []agent.Message {
	if len(msgs) <= minMsgs {
		return msgs
	}
	start := len(msgs) - minMsgs
	cutoff := now.Add(-maxAge)
	for i := start - 1; i >= 0; i-- {
		if !msgWithinAge(msgs[i], cutoff) {
			break
		}
		start = i
	}
	for start < len(msgs) && msgs[start].Role != agent.RoleUser {
		start++
	}
	return msgs[start:]
}

func msgWithinAge(m agent.Message, cutoff time.Time) bool {
	if m.Time == "" {
		return true // assistant replies inherit the surrounding turn's window
	}
	t, err := time.Parse(time.RFC3339, m.Time)
	return err == nil && !t.Before(cutoff)
}

func (a *app) commitSystemTurn(chatKey string, gen int, marker agent.Message, outcome agent.TurnOutcome) bool {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.slotLocked(chatKey).gen != gen {
		return false
	}
	thread := a.state.Thread(chatKey)
	thread.Msgs = appendAndCap(thread.Msgs, append([]agent.Message{marker}, outcome.Persisted...)...)
	thread.Pending = outcome.Pending
	a.state.Threads[chatKey] = thread
	if err := a.saveStateLocked(); err != nil {
		slog.Error("save state", "err", err.Error())
	}
	return true
}

func (a *app) runBackupLoop(ctx context.Context) {
	a.backupStandingAt(time.Now().In(agent.LoadTimezone()))
	ticker := time.NewTicker(backupCheckInterval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			a.backupStandingAt(time.Now().In(agent.LoadTimezone()))
		}
	}
}

func (a *app) backupStandingAt(now time.Time) {
	fs, ok := a.workspace.(*workspace.FS)
	if !ok {
		return
	}
	pWrote, mWrote, err := fs.BackupStanding(now)
	if err != nil {
		slog.Error("standing backup", "err", err.Error())
	}
	if pWrote {
		slog.Info("backed up PERSONA.md")
	}
	if mWrote {
		slog.Info("backed up MEMORY.md")
	}
}
