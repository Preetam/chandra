package main

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"regexp"
	"sort"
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
	if path == "" {
		return nil
	}
	_, err := os.Stat(path)
	if err == nil {
		return nil
	}
	if !os.IsNotExist(err) {
		return err
	}
	return atomicWriteFile(path, []byte(defaultHeartbeatMarkdown), 0600)
}

func loadHeartbeat(path string) string {
	b, err := os.ReadFile(path)
	if err != nil || len(b) == 0 {
		return ""
	}
	return string(b)
}

// isHeartbeatSlot returns true for the checkpoints in PT:
// 7:30 AM, 12:00 PM, 3:00 PM, 7:30 PM, and 11:00 PM.
// 11:00 is the last check-in. Memory consolidation runs at 2:30 AM, after the household is asleep.
func isHeartbeatSlot(hour, min int) bool {
	switch hour {
	case 7, 19:
		return min >= 30
	case 12, 15:
		return true
	case 23:
		return min < 30
	default:
		return false
	}
}

// isNightlyTidySlot returns true during the 2:30 AM PT window for silent memory consolidation.
func isNightlyTidySlot(hour, min int) bool {
	return hour == 2 && min >= 30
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
// line with a PT timestamp (YYYY-MM-DD HH:MM) at or before now.
func hasDueReminder(path string, now time.Time) bool {
	if path == "" {
		return false
	}
	b, err := os.ReadFile(path)
	if err != nil || len(b) == 0 {
		return false
	}
	loc := now.Location()
	for _, line := range strings.Split(string(b), "\n") {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" || strings.HasPrefix(trimmed, "#") {
			continue
		}
		m := reminderTimeRe.FindStringSubmatch(trimmed)
		if len(m) < 2 {
			continue
		}
		due, err := time.ParseInLocation("2006-01-02 15:04", m[1], loc)
		if err != nil {
			continue
		}
		if !due.After(now) {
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
// human reply after them, so the nightly memory pass does not feed its own
// unanswered monologues back into MEMORY.md.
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
			a.checkHeartbeat(ctx)
		}
	}
}

func (a *app) checkHeartbeat(ctx context.Context) {
	loc := loadTimezone()
	a.checkHeartbeatAt(ctx, time.Now().In(loc))
}

func (a *app) checkHeartbeatAt(ctx context.Context, now time.Time) {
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

	loc := now.Location()
	a.mu.Lock()
	primaryChat := a.primaryChatID
	lastAt := a.state.LastHeartbeatAt
	if primaryChat == 0 {
		a.mu.Unlock()
		return
	}

	if lastAt > 0 {
		last := time.Unix(lastAt, 0).In(loc)
		if (last.YearDay() == now.YearDay() && last.Year() == now.Year() && last.Hour() == now.Hour()) || now.Sub(last) < 150*time.Minute {
			a.mu.Unlock()
			return
		}
	}

	chatKey := strconv.FormatInt(primaryChat, 10)
	if _, busy := a.runs[chatKey]; busy {
		a.mu.Unlock()
		return
	}

	a.state.LastHeartbeatAt = now.Unix()
	if err := a.layout.SaveState(a.state); err != nil {
		slog.Error("save heartbeat state", "err", err.Error())
	}

	a.launchHeartbeatLocked(chatKey, primaryChat, now)
	a.mu.Unlock()
}

func (a *app) checkDueRemindersAt(now time.Time) bool {
	if !hasDueReminder(a.layout.RemindersMD, now) {
		return false
	}
	a.mu.Lock()
	primaryChat := a.primaryChatID
	if primaryChat == 0 {
		a.mu.Unlock()
		return false
	}
	if !a.lastReminderAt.IsZero() && now.Sub(a.lastReminderAt) < reminderCooldown {
		a.mu.Unlock()
		return false
	}
	chatKey := strconv.FormatInt(primaryChat, 10)
	if _, busy := a.runs[chatKey]; busy {
		a.mu.Unlock()
		return false
	}
	a.lastReminderAt = now
	a.launchReminderLocked(chatKey, primaryChat, now)
	a.mu.Unlock()
	return true
}

func (a *app) launchReminderLocked(chatKey string, chatID int64, now time.Time) {
	ctx, cancel := context.WithCancel(a.root)
	gen := a.gen[chatKey]
	a.runs[chatKey] = &chatRun{cancel: cancel, gen: gen, heartbeat: true}
	a.wg.Add(1)
	go func() {
		defer a.wg.Done()
		defer cancel()
		a.runReminderTurn(ctx, chatKey, chatID, gen, now)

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
		next := q[0]
		a.queues[chatKey] = q[1:]
		a.launchLocked(chatKey, next)
	}()
}

func (a *app) runReminderTurn(ctx context.Context, chatKey string, chatID int64, gen int, now time.Time) {
	reminders := loadMarkdownFile(a.layout.RemindersMD, "notes/reminders.md")
	if reminders == "" {
		return
	}
	a.mu.Lock()
	if a.gen[chatKey] != gen {
		a.mu.Unlock()
		return
	}
	thread := a.state.getOrInitThread(chatKey)
	snapshot := thread
	a.mu.Unlock()

	turnCtx, turnCancel := context.WithTimeout(ctx, turnTimeout)
	defer turnCancel()

	prompt := buildReminderPrompt(now, reminders)
	remMsg := Msg{
		Role:    "user",
		Content: prompt,
		Sender:  "system",
		ChatID:  chatID,
		Time:    now.In(loadTimezone()).Format(time.RFC3339),
	}
	snapshot.Msgs = append(snapshot.Msgs, remMsg)

	env := InboundEnvelope{
		Timestamp: now,
		ChatID:    chatID,
		Sender:    "system",
		Channel:   "reminder",
	}
	sink := &FileSink{}
	turnCtx = WithFileSink(turnCtx, sink)
	turnMsgs, reply, pending, err := a.engine.RunTurn(turnCtx, snapshot, env, loadPersona(a.layout.PersonaMD), loadMemory(a.layout.MemoryMD))
	if err != nil || ctx.Err() != nil {
		pending = nil
	}
	if !a.stillCurrent(chatKey, gen) {
		return
	}
	if err != nil {
		if !errors.Is(err, context.Canceled) {
			logModelErr(err)
		}
		return
	}
	if isNoResponse(reply) {
		slog.Info("reminder check completed silently")
		return
	}

	a.mu.Lock()
	if a.gen[chatKey] != gen {
		a.mu.Unlock()
		return
	}
	thread = a.state.getOrInitThread(chatKey)
	remMsg.Content = fmt.Sprintf("[Reminder] Current time: %s", now.Format("Monday, Jan 02, 2006 15:04 MST"))
	thread.Msgs = append(thread.Msgs, remMsg)
	thread.Msgs = append(thread.Msgs, turnMsgs...)
	if len(thread.Msgs) > maxTranscriptMsgs {
		thread.Msgs = thread.Msgs[len(thread.Msgs)-maxTranscriptMsgs:]
	}
	thread.Pending = pending
	a.state.Threads[chatKey] = thread
	saveErr := a.layout.SaveState(a.state)
	a.mu.Unlock()

	if saveErr != nil {
		slog.Error("save state", "err", saveErr.Error())
	}
	a.deliver(ctx, chatID, 0, reply, sink.Files())
}

func (a *app) checkNightlyTidyAt(now time.Time) {
	loc := now.Location()
	a.mu.Lock()
	primaryChat := a.primaryChatID
	lastAt := a.state.LastTidyAt
	if primaryChat == 0 || a.tidyRunning {
		a.mu.Unlock()
		return
	}
	if lastAt > 0 {
		last := time.Unix(lastAt, 0).In(loc)
		if last.Year() == now.Year() && last.YearDay() == now.YearDay() {
			a.mu.Unlock()
			return
		}
	}
	a.startMemoryPassLocked(primaryChat, now)
	a.mu.Unlock()
}

// startMemoryPassLocked begins the deep memory pass. The caller holds a.mu.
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
	sort.Strings(keys)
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
			line := strings.TrimSpace(msgToTranscriptLine(m))
			if line == "" {
				continue
			}
			lines = append(lines, line)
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
	_, _, _, err := engine.RunTurn(turnCtx, snapshot, env, loadPersona(a.layout.PersonaMD), loadMemory(a.layout.MemoryMD))
	if err != nil {
		if !errors.Is(err, context.Canceled) {
			logModelErr(err)
		}
		return
	}
	slog.Info("nightly memory consolidation completed")
}

func (a *app) launchHeartbeatLocked(chatKey string, chatID int64, now time.Time) {
	ctx, cancel := context.WithCancel(a.root)
	gen := a.gen[chatKey]
	a.runs[chatKey] = &chatRun{cancel: cancel, gen: gen, heartbeat: true}
	a.wg.Add(1)
	go func() {
		defer a.wg.Done()
		defer cancel()
		a.runHeartbeatTurn(ctx, chatKey, chatID, gen, now)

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
		next := q[0]
		a.queues[chatKey] = q[1:]
		a.launchLocked(chatKey, next)
	}()
}

func (a *app) runHeartbeat(ctx context.Context, chatKey string, gen int, u Update) {
	loc := loadTimezone()
	now := time.Now().In(loc)
	chatID := u.Message.Chat.ID

	a.mu.Lock()
	a.state.LastHeartbeatAt = now.Unix()
	_ = a.layout.SaveState(a.state)
	a.mu.Unlock()

	a.runHeartbeatTurn(ctx, chatKey, chatID, gen, now)
}

func (a *app) runHeartbeatTurn(ctx context.Context, chatKey string, chatID int64, gen int, now time.Time) {
	a.mu.Lock()
	if a.gen[chatKey] != gen {
		a.mu.Unlock()
		return
	}
	thread := a.state.getOrInitThread(chatKey)
	snapshot := thread
	a.mu.Unlock()

	turnCtx, turnCancel := context.WithTimeout(ctx, heartbeatTimeout)
	defer turnCancel()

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

	prompt := buildHeartbeatPrompt(now, loadHeartbeat(a.layout.HeartbeatMD))
	hbMsg := Msg{
		Role:    "user",
		Content: prompt,
		Sender:  "system",
		ChatID:  chatID,
		Time:    now.In(loadTimezone()).Format(time.RFC3339),
	}
	snapshot.Msgs = append(snapshot.Msgs, hbMsg)

	env := InboundEnvelope{
		Timestamp: now,
		ChatID:    chatID,
		Sender:    "system",
		Channel:   "heartbeat",
	}
	sink := &FileSink{}
	turnCtx = WithFileSink(turnCtx, sink)
	engine := *a.engine
	engine.ReasoningEffort = "max"
	turnMsgs, reply, pending, err := engine.RunTurn(turnCtx, snapshot, env, loadPersona(a.layout.PersonaMD), loadMemory(a.layout.MemoryMD))
	if err != nil || ctx.Err() != nil {
		pending = nil
	}

	if !a.stillCurrent(chatKey, gen) {
		return
	}

	if err != nil {
		if !errors.Is(err, context.Canceled) {
			logModelErr(err)
		}
		return
	}

	if isNoResponse(reply) {
		slog.Info("heartbeat completed silently")
		return
	}

	a.mu.Lock()
	if a.gen[chatKey] != gen {
		a.mu.Unlock()
		return
	}
	thread = a.state.getOrInitThread(chatKey)
	hbMsg.Content = buildHeartbeatTranscriptMarker(now)
	thread.Msgs = append(thread.Msgs, hbMsg)
	thread.Msgs = append(thread.Msgs, turnMsgs...)
	if len(thread.Msgs) > maxTranscriptMsgs {
		thread.Msgs = thread.Msgs[len(thread.Msgs)-maxTranscriptMsgs:]
	}
	thread.Pending = pending
	a.state.Threads[chatKey] = thread
	saveErr := a.layout.SaveState(a.state)
	a.mu.Unlock()

	if saveErr != nil {
		slog.Error("save state", "err", saveErr.Error())
	}

	a.deliver(ctx, chatID, 0, reply, sink.Files())
}
