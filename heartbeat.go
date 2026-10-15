package main

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"strconv"
	"time"
)

const (
	heartbeatCheckInterval = 1 * time.Minute
)

const defaultHeartbeatMarkdown = `# Heartbeat checklist

Periodic reviews occur at 9 AM, 12 PM, 3 PM, and 6 PM PT.
Your role is chief of staff: keep the bar high for interrupting.

## Checkpoints
- **09:00 PT (Morning):** Review open priorities, carryovers, or critical threads.
- **12:00 PT (Midday):** Check if any morning thread needs a follow-up or unblocking.
- **15:00 PT (Afternoon):** Check progress on key tracks, pending decisions.
- **18:00 PT (End of day):** Flag unresolved items or loose ends for tomorrow.

## Guidance
- Use available tools (such as reading notes) if you need context before deciding.
- If you have an urgent update, an overdue action item, or a timely recommendation, send a concise message.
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

// isHeartbeatHour returns true for the 4 daytime checkpoints: 9 AM, 12 PM, 3 PM, 6 PM PT.
func isHeartbeatHour(hour int) bool {
	return hour == 9 || hour == 12 || hour == 15 || hour == 18
}

func buildHeartbeatPrompt(now time.Time, heartbeat string) string {
	timeStr := now.Format("Monday, Jan 02, 2006 15:04 MST")
	return fmt.Sprintf(`[Heartbeat check-in]
Current time: %s

<heartbeat>
%s
</heartbeat>

Review ALWAYS.md, the recent conversation, and the heartbeat checklist above as Chief of Staff:
1. Look ahead across today and the next 48–72 hours for deadlines, appointments, prep steps that must happen before an event, and unresolved blockers.
2. Check whether what was already discussed in recent messages makes a reminder redundant—do not repeat nudges that were just answered or handled.
3. If ALWAYS.md has completed items or past dates that should be cleaned up, you may call edit_always even if you stay silent afterward.
4. If something genuinely needs attention right now (or an approved heartbeat item in ALWAYS.md applies), send a sharp, high-signal message. Otherwise reply strictly with [[no response]].`, timeStr, heartbeat)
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
	if !isHeartbeatHour(now.Hour()) {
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
	turnMsgs, reply, pending, err := a.engine.RunTurn(turnCtx, snapshot, env, loadAlways(a.layout.AlwaysMD))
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
