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
)

const (
	heartbeatCheckInterval = 1 * time.Minute
	reminderCooldown       = 10 * time.Minute
)

var reminderTimeRe = regexp.MustCompile(`\b(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2})\b`)

const defaultHeartbeatMarkdown = `# Heartbeat checkpoints

Slot focuses (PT). Silence is the default; speak only when a confirmed fact in MEMORY.md warrants interrupting.

- **07:30 PT (Morning):** Today's confirmed schedule, handoffs, and same-day prep.
- **12:00 PT (Midday):** Active morning threads or errands that need unblocking.
- **15:00 PT (Afternoon):** Same-day pickups or time-sensitive afternoon items.
- **19:30 PT (Evening):** Confirmed prep needed tonight for tomorrow.
- **23:00 PT (Night):** Only something that truly has to happen tonight or first thing tomorrow.
`

func ensureHeartbeatMarkdown(path string) error {
	return ensureFile(path, defaultHeartbeatMarkdown)
}

func loadHeartbeat(path string) string {
	b, err := os.ReadFile(path)
	if err != nil || len(b) == 0 {
		return ""
	}
	return string(b)
}

// isHeartbeatSlot reports whether (hour, minute) in PT is one of the scheduled
// check-in windows: 7:30, 12:00, 15:00, 19:30, and 23:00.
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

// isNightlyTidySlot reports the 2:30 AM PT window for silent maintenance.
func isNightlyTidySlot(hour, minute int) bool {
	return hour == 2 && minute >= 30
}

func buildHeartbeatPrompt(now time.Time, heartbeat string) string {
	timeStr := now.Format("Monday, Jan 02, 2006 15:04 MST")
	return fmt.Sprintf(`[Heartbeat check-in]
Current time: %s

<heartbeat>
%s
</heartbeat>

Review PERSONA.md, MEMORY.md (already loaded above), recent messages, and the slot focus above as Chief of Staff. Read notes/ only if needed.
1. Speak up ONLY when a confirmed, user-stated upcoming milestone (within 24–48h, or a genuine booking/prep dependency) has not been raised yet and a heads-up truly prevents a scramble.
2. Bring finished legwork, not bare questions: if an action is needed (booking, buying, calling), use web search/fetch first so your message delivers actual hours, phone numbers, prices, or concrete options ready to act on.
3. Respect the ~5%% open world: assume they handle most errands, groceries, and past items offline without reporting back. Never proactively nag on grocery lists, routine errands, or unconfirmed status checks, and never invent trips or treat unmentioned holidays as pending decisions.
4. Stay silent (reply strictly [[no response]]) when nothing confirmed needs attention right now, or when you already raised the same item unanswered—never repeat or reframe an unanswered ping even as the date approaches. Do not call edit_file on daytime heartbeats just to bump dates.`, timeStr, heartbeat)
}

func buildHeartbeatTranscriptMarker(now time.Time) string {
	return fmt.Sprintf("[Heartbeat check-in] Current time: %s", now.Format("Monday, Jan 02, 2006 15:04 MST"))
}

func buildReminderPrompt(now time.Time, reminders string) string {
	timeStr := now.Format("Monday, Jan 02, 2006 15:04 MST")
	return fmt.Sprintf(`[Due reminder check]
Current time: %s

--- notes/reminders.md ---
%s

One or more explicit reminders in notes/reminders.md appear due now.
1. Deliver any reminder whose scheduled time is at or before the current time, concisely and pinging the named person with [[Name|sender_id]] if applicable.
2. Remove every delivered (or clearly stale/already-passed) line from notes/reminders.md using edit_file so it never fires again.
3. If nothing is actually due right now, reply strictly [[no response]].`, timeStr, reminders)
}

func buildNightlyTidyPrompt(now time.Time) string {
	timeStr := now.Format("Monday, Jan 02, 2006 15:04 MST")
	return fmt.Sprintf(`[Nightly memory maintenance]
Current time: %s

This is your silent 2:30 AM pass to keep MEMORY.md and notes/ accurate, sourced, and lean. Recent human conversations from every chat follow. Do not send a user-facing message, and do not touch PERSONA.md.
1. Reconcile sourced facts: check recent human messages against MEMORY.md and notes/. Update anything completed, decided, or changed everywhere it appears, tagging new facts, dates, or tasks with [who, date].
2. Prune passed dates and stale one-off items: assume unreported past calendar entries, errands, and week-old grocery/shopping runs were handled offline and drop them instead of keeping "unreported" post-mortems.
3. Keep MEMORY.md compact (~1–2 KB): move bulky reference details (groceries, reading queue, fitness history, budget tables, vendor numbers) into notes/<topic>.md and keep concise pointers in MEMORY.md.
4. Audit for provenance: delete any unsourced speculation, hypothetical plans nobody mentioned (such as unmentioned holiday trips), synthetic countdown deadlines, heartbeat scripts, missed-day counts, or theories about silence. Never invent new calendar entries or derived deadlines.
5. Call edit_file/write_file only if changes are actually needed, then reply strictly with [[no response]].`, timeStr)
}

// hasDueReminder reports whether notes/reminders.md contains any non-heading
// line with a timestamp (YYYY-MM-DD HH:MM in now's zone) at or before now.
func hasDueReminder(path string, now time.Time) bool {
	if path == "" {
		return false
	}
	b, err := os.ReadFile(path)
	if err != nil || len(b) == 0 {
		return false
	}
	loc := now.Location()
	for line := range strings.Lines(string(b)) {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" || strings.HasPrefix(trimmed, "#") {
			continue
		}
		m := reminderTimeRe.FindStringSubmatch(trimmed)
		if len(m) < 2 {
			continue
		}
		due, err := time.ParseInLocation("2006-01-02 15:04", m[1], loc)
		if err == nil && !due.After(now) {
			return true
		}
	}
	return false
}

func isHeartbeatMarker(m Msg) bool {
	return m.Role == "user" && m.Sender == "system" && strings.HasPrefix(m.Content, "[Heartbeat check-in]")
}

func isHumanMessage(m Msg) bool {
	return m.Role == "user" && m.Sender != "system"
}

// filterUnansweredHeartbeats drops heartbeat check-in turns that received no
// human reply after them, so the nightly maintenance pass does not feed its
// own unanswered monologues back into MEMORY.md.
func filterUnansweredHeartbeats(msgs []Msg) []Msg {
	out := make([]Msg, 0, len(msgs))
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

func (a *app) runHeartbeatLoop(ctx context.Context) {
	a.wg.Add(1)
	defer a.wg.Done()

	ticker := time.NewTicker(heartbeatCheckInterval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			a.checkHeartbeat()
		}
	}
}

func (a *app) checkHeartbeat() {
	a.checkHeartbeatAt(time.Now().In(loadTimezone()))
}

func (a *app) checkHeartbeatAt(now time.Time) {
	if a.checkDueRemindersAt(now) {
		return
	}
	if isNightlyTidySlot(now.Hour(), now.Minute()) {
		a.checkNightlyTidyAt(now)
		return
	}
	if !isHeartbeatSlot(now.Hour(), now.Minute()) {
		return
	}

	a.mu.Lock()
	defer a.mu.Unlock()

	if a.primaryChatID == 0 {
		return
	}
	if a.state.LastHeartbeatAt > 0 {
		last := time.Unix(a.state.LastHeartbeatAt, 0).In(now.Location())
		sameHour := last.Year() == now.Year() && last.YearDay() == now.YearDay() && last.Hour() == now.Hour()
		if sameHour || now.Sub(last) < 150*time.Minute {
			return
		}
	}
	chatKey := strconv.FormatInt(a.primaryChatID, 10)
	if _, busy := a.runs[chatKey]; busy {
		return
	}

	a.state.LastHeartbeatAt = now.Unix()
	if err := a.layout.SaveState(a.state); err != nil {
		slog.Error("save heartbeat state", "err", err.Error())
	}
	chatID := a.primaryChatID
	a.startRunLocked(chatKey, true, func(runCtx context.Context, gen int) {
		a.runHeartbeatTurn(runCtx, chatKey, chatID, gen, now)
	})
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
	a.startRunLocked(chatKey, true, func(runCtx context.Context, gen int) {
		a.runReminderTurn(runCtx, chatKey, chatID, gen, now)
	})
	return true
}

func (a *app) checkNightlyTidyAt(now time.Time) {
	a.mu.Lock()
	defer a.mu.Unlock()

	if a.primaryChatID == 0 || a.tidyRunning {
		return
	}
	if a.state.LastTidyAt > 0 {
		last := time.Unix(a.state.LastTidyAt, 0).In(now.Location())
		if last.Year() == now.Year() && last.YearDay() == now.YearDay() {
			return
		}
	}
	a.startMemoryPassLocked(a.primaryChatID, now)
}

// startMemoryPassLocked begins the deep maintenance pass. The caller holds a.mu.
// It does not take the chat run lock, so a live message is still answered.
func (a *app) startMemoryPassLocked(chatID int64, now time.Time) bool {
	if a.tidyRunning {
		return false
	}
	a.tidyRunning = true
	a.state.LastTidyAt = now.Unix()
	if err := a.layout.SaveState(a.state); err != nil {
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

func digestThreads(threads map[string]ChatThread) string {
	if len(threads) == 0 {
		return ""
	}
	keys := make([]string, 0, len(threads))
	for key := range threads {
		keys = append(keys, key)
	}
	slices.Sort(keys)

	var b strings.Builder
	wroteChat := false
	for _, key := range keys {
		var lines []string
		for _, m := range filterUnansweredHeartbeats(threads[key].Msgs) {
			if m.Role != "user" && m.Role != "assistant" {
				continue
			}
			if m.Role == "assistant" && len(m.ToolCalls) > 0 && strings.TrimSpace(m.Content) == "" {
				continue
			}
			if line := strings.TrimSpace(msgToTranscriptLine(m)); line != "" {
				lines = append(lines, line)
			}
		}
		if len(lines) > 20 {
			lines = lines[len(lines)-20:]
		}
		if len(lines) == 0 {
			continue
		}
		if !wroteChat {
			b.WriteString("\n\nRecent messages from every chat:")
			wroteChat = true
		}
		b.WriteString("\n\nChat ")
		b.WriteString(key)
		b.WriteByte('\n')
		for _, line := range lines {
			b.WriteString(line)
			b.WriteByte('\n')
		}
	}
	if !wroteChat {
		return ""
	}
	const maxDigest = 12000
	out := b.String()
	if len(out) > maxDigest {
		out = out[len(out)-maxDigest:]
	}
	return out
}

func (a *app) runNightlyTidyTurn(ctx context.Context, chatID int64, now time.Time, digest string) {
	a.backupStandingAt(now)

	turnCtx, turnCancel := context.WithTimeout(ctx, nightlyTidyTimeout)
	defer turnCancel()

	snapshot := ChatThread{Msgs: []Msg{{
		Role:    "user",
		Content: buildNightlyTidyPrompt(now) + digest,
		Sender:  "system",
		ChatID:  chatID,
		Time:    now.In(loadTimezone()).Format(time.RFC3339),
	}}}
	env := InboundEnvelope{
		Timestamp: now,
		ChatID:    chatID,
		Sender:    "system",
		Channel:   "nightly_tidy",
	}
	engine := *a.engine
	engine.ReasoningEffort = "max"
	_, _, _, err := engine.RunTurn(turnCtx, snapshot, env, a.workspace.LoadPersona(), a.workspace.LoadMemory())
	if err != nil {
		if !errors.Is(err, context.Canceled) {
			logModelErr(err)
		}
		return
	}
	slog.Info("nightly memory consolidation completed")
}

func (a *app) runHeartbeat(ctx context.Context, chatKey string, gen int, u Update) {
	now := time.Now().In(loadTimezone())
	chatID := u.Message.Chat.ID

	a.mu.Lock()
	a.state.LastHeartbeatAt = now.Unix()
	_ = a.layout.SaveState(a.state)
	a.mu.Unlock()

	a.runHeartbeatTurn(ctx, chatKey, chatID, gen, now)
}

func (a *app) runHeartbeatTurn(ctx context.Context, chatKey string, chatID int64, gen int, now time.Time) {
	a.runSystemTurn(ctx, systemTurn{
		chatKey:    chatKey,
		chatID:     chatID,
		gen:        gen,
		now:        now,
		channel:    "heartbeat",
		prompt:     buildHeartbeatPrompt(now, loadHeartbeat(a.layout.HeartbeatMD)),
		marker:     buildHeartbeatTranscriptMarker(now),
		effort:     "max",
		timeout:    heartbeatTimeout,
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
		prompt:    buildReminderPrompt(now, reminders),
		marker:    fmt.Sprintf("[Reminder] Current time: %s", now.Format("Monday, Jan 02, 2006 15:04 MST")),
		effort:    "high",
		timeout:   turnTimeout,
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
	a.mu.Lock()
	if a.gen[st.chatKey] != st.gen {
		a.mu.Unlock()
		return
	}
	snapshot := a.state.getOrInitThread(st.chatKey)
	a.mu.Unlock()

	turnCtx, turnCancel := context.WithTimeout(ctx, st.timeout)
	defer turnCancel()

	if st.compressOK {
		if estimateTokens(snapshot) > toolCompressThreshold {
			if err := maybeCompressToolRounds(turnCtx, a.llm, a.model, &snapshot); err != nil {
				logModelErr(err)
			}
		}
		if estimateTokens(snapshot) > tokenThreshold {
			if err := maybeSummarize(turnCtx, a.llm, a.model, &snapshot); err != nil {
				logModelErr(err)
			}
		}
	}

	sysMsg := Msg{
		Role:    "user",
		Content: st.prompt,
		Sender:  "system",
		ChatID:  st.chatID,
		Time:    st.now.In(loadTimezone()).Format(time.RFC3339),
	}
	snapshot.Msgs = append(snapshot.Msgs, sysMsg)

	env := InboundEnvelope{
		Timestamp: st.now,
		ChatID:    st.chatID,
		Sender:    "system",
		Channel:   st.channel,
	}
	sink := &FileSink{}
	turnCtx = WithFileSink(turnCtx, sink)
	engine := *a.engine
	engine.ReasoningEffort = st.effort
	turnMsgs, reply, pending, err := engine.RunTurn(turnCtx, snapshot, env, a.workspace.LoadPersona(), a.workspace.LoadMemory())
	if err != nil || ctx.Err() != nil {
		pending = nil
	}
	if !a.stillCurrent(st.chatKey, st.gen) {
		return
	}
	if err != nil {
		if !errors.Is(err, context.Canceled) {
			logModelErr(err)
		}
		return
	}
	if isNoResponse(reply) {
		slog.Info(st.silentLog)
		return
	}

	a.mu.Lock()
	if a.gen[st.chatKey] != st.gen {
		a.mu.Unlock()
		return
	}
	thread := a.state.getOrInitThread(st.chatKey)
	sysMsg.Content = st.marker
	thread.Msgs = append(thread.Msgs, sysMsg)
	thread.Msgs = append(thread.Msgs, turnMsgs...)
	if len(thread.Msgs) > maxTranscriptMsgs {
		thread.Msgs = thread.Msgs[len(thread.Msgs)-maxTranscriptMsgs:]
	}
	thread.Pending = pending
	a.state.Threads[st.chatKey] = thread
	saveErr := a.layout.SaveState(a.state)
	a.mu.Unlock()

	if saveErr != nil {
		slog.Error("save state", "err", saveErr.Error())
	}
	a.deliver(ctx, st.chatID, 0, reply, sink.Files())
}
