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
	chatKey := strconv.FormatInt(a.primaryChatID, 10)
	if _, busy := a.runs[chatKey]; busy {
		return
	}
	a.state.LastHeartbeatAt = now.Unix()
	if err := a.saveStateLocked(); err != nil {
		slog.Error("save heartbeat state", "err", err.Error())
	}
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
	if _, busy := a.runs[chatKey]; busy {
		return false
	}
	a.lastReminderAt = now
	chatID := a.primaryChatID
	a.startRunLocked(chatKey, true, func(ctx context.Context, gen int) {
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
	a.state.LastTidyAt = now.Unix()
	if err := a.saveStateLocked(); err != nil {
		slog.Error("save nightly tidy state", "err", err.Error())
	}
	digest := digestThreads(a.state.Threads)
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
		Role:    "user",
		Content: agent.BuildNightlyPrompt(now) + digest,
		Sender:  "system",
		ChatID:  chatID,
		Time:    now.In(agent.LoadTimezone()).Format(time.RFC3339),
	}}}
	env := agent.InboundEnvelope{Timestamp: now, ChatID: chatID, Sender: "system", Channel: "nightly_tidy"}
	engine := *a.engine
	engine.ReasoningEffort = "max"
	if _, err := engine.RunTurn(turnCtx, snapshot, env, a.workspace.LoadPersona(), a.workspace.LoadMemory()); err != nil {
		if !errors.Is(err, context.Canceled) {
			logModelErr(err)
		}
		return
	}
	slog.Info("nightly memory consolidation completed")
}

func (a *app) runManualHeartbeat(ctx context.Context, chatKey string, gen int, u telegram.Update) {
	now := time.Now().In(agent.LoadTimezone())
	a.mu.Lock()
	a.state.LastHeartbeatAt = now.Unix()
	_ = a.saveStateLocked()
	a.mu.Unlock()
	a.runHeartbeatTurn(ctx, chatKey, u.Message.Chat.ID, gen, now)
}

func (a *app) runHeartbeatTurn(ctx context.Context, chatKey string, chatID int64, gen int, now time.Time) {
	hb := loadOptionalText(a.layout.HeartbeatMD)
	a.runSystemTurn(ctx, systemTurn{
		chatKey:    chatKey,
		chatID:     chatID,
		gen:        gen,
		now:        now,
		channel:    "heartbeat",
		prompt:     agent.BuildHeartbeatPrompt(now, hb),
		marker:     agent.HeartbeatMarker(now),
		effort:     "max",
		timeout:    agent.HeartbeatTimeout,
		silentLog:  "heartbeat completed silently",
		compressOK: true,
	})
}

func (a *app) runReminderTurn(ctx context.Context, chatKey string, chatID int64, gen int, now time.Time) {
	reminders := a.workspace.Load("notes/reminders.md")
	if reminders == "" {
		return
	}
	a.runSystemTurn(ctx, systemTurn{
		chatKey:   chatKey,
		chatID:    chatID,
		gen:       gen,
		now:       now,
		channel:   "reminder",
		prompt:    agent.BuildReminderPrompt(now, reminders),
		marker:    fmt.Sprintf("[Reminder] Current time: %s", now.Format("Monday, Jan 02, 2006 15:04 MST")),
		effort:    "high",
		timeout:   agent.TurnTimeout,
		silentLog: "reminder check completed silently",
	})
}

type systemTurn struct {
	chatKey    string
	chatID     int64
	gen        int
	now        time.Time
	channel    string
	prompt     string
	marker     string
	effort     string
	timeout    time.Duration
	silentLog  string
	compressOK bool
}

func (a *app) runSystemTurn(ctx context.Context, st systemTurn) {
	snapshot, ok := a.snapshotThread(st.chatKey, st.gen)
	if !ok {
		return
	}
	turnCtx, cancel := context.WithTimeout(ctx, st.timeout)
	defer cancel()

	if st.compressOK {
		a.compactIfNeeded(turnCtx, &snapshot)
	}
	sysMsg := agent.Message{
		Role:    "user",
		Content: st.prompt,
		Sender:  "system",
		ChatID:  st.chatID,
		Time:    st.now.In(agent.LoadTimezone()).Format(time.RFC3339),
	}
	snapshot.Msgs = append(snapshot.Msgs, sysMsg)

	engine := *a.engine
	engine.ReasoningEffort = st.effort
	env := agent.InboundEnvelope{Timestamp: st.now, ChatID: st.chatID, Sender: "system", Channel: st.channel}
	outcome, err := engine.RunTurn(turnCtx, snapshot, env, a.workspace.LoadPersona(), a.workspace.LoadMemory())
	if err != nil || ctx.Err() != nil {
		if err != nil && !errors.Is(err, context.Canceled) {
			logModelErr(err)
		}
		return
	}
	if !a.stillCurrent(st.chatKey, st.gen) {
		return
	}
	if agent.IsNoResponse(outcome.Reply) {
		slog.Info(st.silentLog)
		return
	}
	sysMsg.Content = st.marker
	if !a.commitSystemTurn(st.chatKey, st.gen, sysMsg, outcome) {
		return
	}
	a.deliver(ctx, st.chatID, 0, outcome.Reply, outcome.Outbound)
}

func (a *app) snapshotThread(chatKey string, gen int) (agent.Thread, bool) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.gen[chatKey] != gen {
		return agent.Thread{}, false
	}
	return a.state.Thread(chatKey), true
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

func digestThreads(threads map[string]agent.Thread) string {
	keys := sortedThreadKeys(threads)
	if len(keys) == 0 {
		return ""
	}
	var b strings.Builder
	wrote := false
	for _, key := range keys {
		lines := threadDigestLines(threads[key].Msgs)
		if len(lines) == 0 {
			continue
		}
		if !wrote {
			b.WriteString("\n\nRecent messages from every chat:")
			wrote = true
		}
		writeDigestSection(&b, key, lines)
	}
	if !wrote {
		return ""
	}
	out := b.String()
	if len(out) > maxDigestBytes {
		return out[len(out)-maxDigestBytes:]
	}
	return out
}

func sortedThreadKeys(threads map[string]agent.Thread) []string {
	keys := make([]string, 0, len(threads))
	for k := range threads {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	return keys
}

func threadDigestLines(msgs []agent.Message) []string {
	var lines []string
	for _, m := range filterUnansweredHeartbeats(msgs) {
		if line, ok := digestLine(m); ok {
			lines = append(lines, line)
		}
	}
	if len(lines) > maxDigestLinesPerLog {
		return lines[len(lines)-maxDigestLinesPerLog:]
	}
	return lines
}

func digestLine(m agent.Message) (string, bool) {
	if m.Role != "user" && m.Role != "assistant" {
		return "", false
	}
	if m.Role == "assistant" && len(m.ToolCalls) > 0 && strings.TrimSpace(m.Content) == "" {
		return "", false
	}
	line := strings.TrimSpace(agent.MsgToTranscriptLine(m))
	return line, line != ""
}

func writeDigestSection(b *strings.Builder, key string, lines []string) {
	b.WriteString("\n\nChat ")
	b.WriteString(key)
	b.WriteByte('\n')
	for _, line := range lines {
		b.WriteString(line)
		b.WriteByte('\n')
	}
}

func isHeartbeatMarker(m agent.Message) bool {
	return m.Role == "user" && m.Sender == "system" && strings.HasPrefix(m.Content, "[Heartbeat check-in]")
}

func isHumanMessage(m agent.Message) bool {
	return m.Role == "user" && m.Sender != "system"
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
		for end < len(msgs) && msgs[end].Role != "user" {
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
