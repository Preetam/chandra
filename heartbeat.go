package main

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"sort"
	"strconv"
	"strings"
	"time"
)

const (
	heartbeatCheckInterval = 1 * time.Minute
)

const defaultHeartbeatMarkdown = `# Heartbeat checklist

Periodic reviews occur at 7:30 AM, 12:00 PM, 3:00 PM, 7:30 PM, and 11:00 PM PT.
Your role is chief of staff: keep the bar high for interrupting. Silence is the default.

## Checkpoints
- **07:30 PT (Morning kickoff):** Surface today's schedule, time-critical handoffs, and any morning prep while everyone is up and primed.
- **12:00 PT (Midday):** Check if any morning thread or errand needs a follow-up or unblocking.
- **15:00 PT (Afternoon):** Check progress on key tracks, afternoon pickups, or pending decisions before end of workday.
- **19:30 PT (Evening):** Flag unresolved items, car-load/packing prep for tonight, or loose ends for tomorrow.
- **23:00 PT (Night):** One last look before bed. Tomorrow's first commitment, and anything that has to happen tonight. Do not repeat the 7:30 PM list.

## Guidance
- Verify against recent chat messages so you never nag about something already completed or already raised today.
- If recent heartbeats went unanswered, do not repeat the same open item or send filler—wait until the user engages or a genuinely new, time-critical deadline arrives.
- Never use a heartbeat just for small talk or a standalone vocabulary word.
- If there is nothing meaningful or actionable requiring attention right now, reply strictly with:
  [[no response]]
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

Review <persona>, <memory>, the recent conversation, and the heartbeat checklist above as Chief of Staff:
1. Think 3–10 steps ahead across multiple horizons (today, next 7 days, 2–4 weeks, and 1–6 month deadlines): work backward from trips, appointments, expirations (FSA, leases, cancellations), and holidays to spot unstated prerequisites—gear at destination, shipping/booking lead times, childcare/payroll shifts, and schedule collisions—before they become last-minute scrambles.
2. Only surface what adds real leverage right now—an unaddressed dependency whose lead-time window is opening/closing, a non-obvious collision, or a concrete run-of-show when the day warrants it. Do not state things they obviously know unless there is a timing trap or missing link attached.
3. Check recent messages first: never repeat an item you already raised today, and if earlier heartbeats went unanswered, stay silent unless an imminent deadline is about to slip.
4. Never use a heartbeat for small talk or standalone vocabulary words, and do not call edit_memory on a daytime heartbeat just to bump dates or mark "(TODAY)"—leave routine cleanup to the 2:30 AM memory pass.
5. Silence is the strong default. If nothing genuinely high-leverage and timely needs attention right now, reply strictly with [[no response]].`, timeStr, heartbeat)
}

func buildHeartbeatTranscriptMarker(now time.Time) string {
	return fmt.Sprintf("[Heartbeat check-in] Current time: %s", now.Format("Monday, Jan 02, 2006 15:04 MST"))
}

func buildNightlyTidyPrompt(now time.Time) string {
	timeStr := now.Format("Monday, Jan 02, 2006 15:04 MST")
	return fmt.Sprintf(`[Nightly memory consolidation & lookahead]
Current time: %s

This is your silent 2:30 AM pass to organize MEMORY.md and think 3–10 steps ahead before the 7:30 AM check-in. Recent messages from every chat follow. Do not send a user-facing message, and do not touch PERSONA.md.
1. Reconcile with recent conversation: check recent messages against <memory>. Update anything completed, decided, or changed everywhere it appears so stale state never triggers false reminders.
2. Synthesize patterns & cross-section arcs: step back and read <memory> as one connected story, not separate drawers. Look for longitudinal patterns—why a daily habit or streak started when it did relative to medical visits or milestones, where a prior habit stalled (and what upcoming trip or crunch threatens to break an active streak the same way), and where spending, health, or family logistics intersect. Replace passive "just log X" clerk notes with sharp context on the underlying arc, upcoming disruption risks (e.g., how a daily routine survives an out-of-town trip), and at most one high-value question worth asking when natural.
3. Pre-compute 3–10 step lookahead: scan the next 1–8 weeks for unaddressed critical-path dependencies (booking/shipping lead times, destination gear like car seats/cribs/supplies, childcare/holiday coverage, expiring funds or notice windows) and record concrete action windows tersely in MEMORY.md.
4. Deduplicate and prune dead weight: merge repeated items into one place, and remove past calendar entries, finished one-off errands, and old research that no longer affects future decisions. Keep bullets terse and token-efficient.
5. Use edit_memory to apply cleanups, pattern links, and lookahead notes, then reply strictly with [[no response]].`, timeStr)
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
	b.WriteString("\n\nRecent messages from every chat:")
	for _, key := range keys {
		var lines []string
		for _, m := range threads[key].Msgs {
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
		b.WriteString("\n\nChat ")
		b.WriteString(key)
		b.WriteByte('\n')
		for _, line := range lines {
			b.WriteString(line)
			b.WriteByte('\n')
		}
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
	a.runs[chatKey] = &chatRun{cancel: cancel, gen: gen}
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

	turnCtx, turnCancel := context.WithTimeout(ctx, turnTimeout)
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
