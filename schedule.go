package main

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"regexp"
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
	reminderCooldown     = 10 * time.Minute
	heartbeatMinGap      = 150 * time.Minute
	maxDigestBytes       = 12_000
	maxDigestLinesPerLog = 20
	nightlyDigestMaxAge  = 36 * time.Hour
	systemTurnHistoryMax = 24
	systemTurnHistoryAge = 7 * 24 * time.Hour
	systemTurnMaxTokens  = 20_000
)

var reminderTimeRe = regexp.MustCompile(`\b(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2})\b`)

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

// hasDueReminder reports whether notes/reminders.md contains any non-heading
// line whose YYYY-MM-DD HH:MM timestamp (in now's zone) is at or before now.
func hasDueReminder(path string, now time.Time) bool {
	if path == "" {
		return false
	}
	b, err := os.ReadFile(path)
	if err != nil || len(b) == 0 {
		return false
	}
	for line := range strings.Lines(string(b)) {
		if lineDueAt(line, now) {
			return true
		}
	}
	return false
}

func lineDueAt(line string, now time.Time) bool {
	trimmed := strings.TrimSpace(line)
	if trimmed == "" || strings.HasPrefix(trimmed, "#") {
		return false
	}
	m := reminderTimeRe.FindStringSubmatch(trimmed)
	if len(m) < 2 {
		return false
	}
	due, err := time.ParseInLocation("2006-01-02 15:04", m[1], now.Location())
	return err == nil && !due.After(now)
}

func (a *app) runScheduleLoop(ctx context.Context) {
	a.wg.Add(1)
	defer a.wg.Done()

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

func (a *app) checkScheduleAt(now time.Time) {
	if a.checkDueRemindersAt(now) {
		return
	}
	if isNightlyTidySlot(now.Hour(), now.Minute()) {
		a.checkNightlyTidyAt(now)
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
	if !a.lastHeartbeatAttempt.IsZero() && now.Sub(a.lastHeartbeatAttempt) < reminderCooldown {
		return
	}
	chatKey := strconv.FormatInt(a.primaryChatID, 10)
	if a.chatBusyLocked(chatKey) {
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
	if !hasDueReminder(a.layout.RemindersMD, now) {
		return false
	}
	a.mu.Lock()
	defer a.mu.Unlock()

	if a.primaryChatID == 0 {
		return false
	}
	if !a.lastReminderAt.IsZero() && now.Sub(a.lastReminderAt) < reminderCooldown {
		return false
	}
	chatKey := strconv.FormatInt(a.primaryChatID, 10)
	if a.chatBusyLocked(chatKey) {
		return false
	}
	a.lastReminderAt = now
	chatID := a.primaryChatID
	a.startRunLocked(chatKey, false, func(ctx context.Context, gen int) {
		a.runReminderTurn(ctx, chatKey, chatID, gen, now)
	})
	return true
}

func (a *app) checkNightlyTidyAt(now time.Time) {
	a.mu.Lock()
	defer a.mu.Unlock()

	if a.primaryChatID == 0 || a.tidyRunning || sameCalendarDay(a.state.LastTidyAt, now) {
		return
	}
	if !a.lastTidyAttempt.IsZero() && now.Sub(a.lastTidyAttempt) < reminderCooldown {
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
	digest := digestThreads(a.state.Threads, now)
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
	engine.MaxRounds = agent.MaxMaintenanceRoundLoops
	if _, err := engine.RunTurn(turnCtx, snapshot, env, a.workspace.LoadPersona(), a.workspace.LoadMemory()); err != nil {
		if !errors.Is(err, context.Canceled) {
			logModelErr(err)
		}
		return
	}
	a.recordTidyCompleted(now)
	slog.Info("nightly memory consolidation completed")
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
// full warm-cached transcript into MEMORY.md / notes/ after idleConsolidateDelay
// of silence.
func (a *app) scheduleIdleConsolidation(chatKey string, chatID int64, gen int) {
	if idleConsolidateDelay <= 0 {
		return
	}
	a.mu.Lock()
	defer a.mu.Unlock()

	if a.root.Err() != nil || a.gen[chatKey] != gen {
		return
	}
	a.stopIdleTimerLocked(chatKey)
	a.idleTimers[chatKey] = time.AfterFunc(idleConsolidateDelay, func() {
		a.triggerIdleConsolidation(chatKey, chatID, gen)
	})
}

func (a *app) triggerIdleConsolidation(chatKey string, chatID int64, gen int) {
	a.mu.Lock()
	defer a.mu.Unlock()

	delete(a.idleTimers, chatKey)
	if a.root.Err() != nil || a.gen[chatKey] != gen {
		return
	}
	if a.chatBusyLocked(chatKey) {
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

	snapshot.Msgs = append(snapshot.Msgs, agent.Message{
		Role:    agent.RoleUser,
		Content: agent.BuildIdleConsolidationPrompt(now),
		Sender:  agent.SenderSystem,
		ChatID:  chatID,
		Time:    now.In(agent.LoadTimezone()).Format(time.RFC3339),
	})
	env := agent.InboundEnvelope{Timestamp: now, ChatID: chatID, Sender: agent.SenderSystem, Channel: "idle_tidy"}
	engine := *a.engine
	engine.ReasoningEffort = agent.EffortMax
	engine.MaxRounds = agent.MaxMaintenanceRoundLoops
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
	if a.gen[chatKey] != gen {
		return agent.Thread{}, false
	}
	t := a.state.Thread(chatKey)
	msgs := make([]agent.Message, len(t.Msgs))
	copy(msgs, t.Msgs)
	t.Msgs = msgs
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

func (a *app) runReminderTurn(ctx context.Context, chatKey string, chatID int64, gen int, now time.Time) {
	reminders := a.workspace.Load("notes/reminders.md")
	if reminders == "" {
		return
	}
	_ = a.runSystemTurn(ctx, systemTurn{
		chatKey:   chatKey,
		chatID:    chatID,
		gen:       gen,
		now:       now,
		channel:   "reminder",
		prompt:    agent.BuildReminderPrompt(now, reminders),
		marker:    fmt.Sprintf("[Reminder] Current time: %s", now.Format("Monday, Jan 02, 2006 15:04 MST")),
		effort:    agent.EffortMax,
		timeout:   agent.TurnTimeout,
		silentLog: "reminder check completed silently",
	})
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
	if a.gen[chatKey] != gen {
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
	if a.gen[chatKey] != gen {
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

// --- Nightly digest & daily backups ---

type chatDigest struct {
	key   string
	lines []string
}

func digestThreads(threads map[string]agent.Thread, now time.Time) string {
	cutoff := now.Add(-nightlyDigestMaxAge)
	sections := collectDigestSections(threads, cutoff)
	if len(sections) == 0 {
		return ""
	}
	const header = "\n\nRecent messages from every chat:"
	var b strings.Builder
	wrote := false
	remaining := maxDigestBytes - len(header)
	for i, sec := range sections {
		share := remaining / (len(sections) - i)
		secHeader := "\n\nChat " + sec.key + "\n"
		body := joinNewestLines(sec.lines, share-len(secHeader))
		if body == "" {
			continue
		}
		if !wrote {
			b.WriteString(header)
			wrote = true
		}
		b.WriteString(secHeader)
		b.WriteString(body)
		remaining -= len(secHeader) + len(body)
	}
	return b.String()
}

func collectDigestSections(threads map[string]agent.Thread, cutoff time.Time) []chatDigest {
	keys := sortedThreadKeys(threads)
	out := make([]chatDigest, 0, len(keys))
	for _, key := range keys {
		if lines := threadDigestLines(threads[key].Msgs, cutoff); len(lines) > 0 {
			out = append(out, chatDigest{key: key, lines: lines})
		}
	}
	return out
}

func joinNewestLines(lines []string, budget int) string {
	if budget <= 0 || len(lines) == 0 {
		return ""
	}
	start := len(lines)
	used := 0
	for i := len(lines) - 1; i >= 0; i-- {
		need := len(lines[i]) + 1
		if used+need > budget {
			break
		}
		used += need
		start = i
	}
	if start == len(lines) {
		return ""
	}
	var b strings.Builder
	for _, line := range lines[start:] {
		b.WriteString(line)
		b.WriteByte('\n')
	}
	return b.String()
}

func sortedThreadKeys(threads map[string]agent.Thread) []string {
	keys := make([]string, 0, len(threads))
	for k := range threads {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	return keys
}

func threadDigestLines(msgs []agent.Message, cutoff time.Time) []string {
	var lines []string
	for _, m := range recentDigestMsgs(filterUnansweredHeartbeats(msgs), cutoff) {
		if line, ok := digestLine(m); ok {
			lines = append(lines, line)
		}
	}
	if len(lines) > maxDigestLinesPerLog {
		return lines[len(lines)-maxDigestLinesPerLog:]
	}
	return lines
}

// recentDigestMsgs keeps only turns whose user message is within cutoff (or
// has no timestamp), so assistant replies inherit their user turn's age and
// month-old messages are never re-ingested into the nightly pass.
func recentDigestMsgs(msgs []agent.Message, cutoff time.Time) []agent.Message {
	out := make([]agent.Message, 0, len(msgs))
	inWindow := false
	for _, m := range msgs {
		if m.Role == agent.RoleUser {
			inWindow = userMsgWithinCutoff(m, cutoff)
		}
		if inWindow {
			out = append(out, m)
		}
	}
	return out
}

func userMsgWithinCutoff(m agent.Message, cutoff time.Time) bool {
	if m.Time == "" {
		return true
	}
	t, err := time.Parse(time.RFC3339, m.Time)
	return err == nil && !t.Before(cutoff)
}

func digestLine(m agent.Message) (string, bool) {
	if m.Role != agent.RoleUser && m.Role != agent.RoleAssistant {
		return "", false
	}
	if m.Role == agent.RoleAssistant && len(m.ToolCalls) > 0 && strings.TrimSpace(m.Content) == "" {
		return "", false
	}
	line := strings.TrimSpace(agent.MsgToTranscriptLine(m))
	return line, line != ""
}

func isHeartbeatMarker(m agent.Message) bool {
	return m.Role == agent.RoleUser && m.Sender == agent.SenderSystem && strings.HasPrefix(m.Content, "[Heartbeat check-in]")
}

func isHumanMessage(m agent.Message) bool {
	return m.Role == agent.RoleUser && m.Sender != agent.SenderSystem
}

// filterUnansweredHeartbeats removes spoken heartbeat turns that received no
// human reply after them, preventing the nightly pass from self-feeding.
func filterUnansweredHeartbeats(msgs []agent.Message) []agent.Message {
	out := make([]agent.Message, 0, len(msgs))
	for i := 0; i < len(msgs); {
		if !isHeartbeatMarker(msgs[i]) {
			out = append(out, msgs[i])
			i++
			continue
		}
		end := i + 1
		for end < len(msgs) && msgs[end].Role != agent.RoleUser {
			end++
		}
		if end < len(msgs) && isHumanMessage(msgs[end]) {
			out = append(out, msgs[i:end]...)
		}
		i = end
	}
	return out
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

func loadOptionalText(path string) string {
	b, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	return string(b)
}
