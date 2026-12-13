package main

import (
	"os"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/Preetam/chandra/internal/agent"
)

const (
	maxDigestBytes       = 12_000
	maxDigestLinesPerLog = 20
	nightlyDigestMaxAge  = 36 * time.Hour
)

var (
	reminderTimeRe  = regexp.MustCompile(`\b(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2})\b`)
	dailyReminderRe = regexp.MustCompile(`(?i)\bdaily\s+(\d{2}):(\d{2})\b`)
	reminderChatRe  = regexp.MustCompile(`\bchat:(-?\d+)\b`)
)

const dailyReminderWindow = 30 * time.Minute

type dueReminder struct {
	chatID   int64
	dailyKey string // non-empty for daily HH:MM rules (e.g. "daily 21:30")
}

// dueReminders scans notes/reminders.md for any open bullet line due at now:
// either a one-off "YYYY-MM-DD HH:MM" timestamp at or before now, or a
// recurring "daily HH:MM" rule within dailyReminderWindow of today's HH:MM
// that is not already stamped with today's "last:YYYY-MM-DD". Lines without
// an explicit "chat:<id>" tag default to defaultChat. Zero tokens are spent
// when nothing is due.
func dueReminders(path string, now time.Time, defaultChat int64) []dueReminder {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil
	}
	loc := now.Location()
	var due []dueReminder
	for line := range strings.SplitSeq(string(b), "\n") {
		if r, ok := parseDueReminderLine(line, now, loc, defaultChat); ok {
			due = append(due, r)
		}
	}
	return due
}

// hasDueReminder reports whether path has at least one due reminder at now.
func hasDueReminder(path string, now time.Time) bool {
	return len(dueReminders(path, now, 0)) > 0
}

func parseDueReminderLine(line string, now time.Time, loc *time.Location, defaultChat int64) (dueReminder, bool) {
	trimmed := strings.TrimSpace(line)
	if !strings.HasPrefix(trimmed, "-") || strings.HasPrefix(strings.ToLower(trimmed), "- [x]") {
		return dueReminder{}, false
	}
	chatID := reminderTargetChat(trimmed, defaultChat)
	if dailyKey, ok := matchDueDailyReminder(trimmed, now, loc); ok {
		return dueReminder{chatID: chatID, dailyKey: dailyKey}, true
	}
	if matchDueOneOffReminder(trimmed, now, loc) {
		return dueReminder{chatID: chatID}, true
	}
	return dueReminder{}, false
}

func reminderTargetChat(line string, defaultChat int64) int64 {
	m := reminderChatRe.FindStringSubmatch(line)
	if len(m) < 2 {
		return defaultChat
	}
	id, err := strconv.ParseInt(m[1], 10, 64)
	if err != nil || id == 0 {
		return defaultChat
	}
	return id
}

func matchDueOneOffReminder(line string, now time.Time, loc *time.Location) bool {
	m := reminderTimeRe.FindStringSubmatch(line)
	if len(m) < 2 {
		return false
	}
	ts, err := time.ParseInLocation("2006-01-02 15:04", m[1], loc)
	return err == nil && !ts.After(now)
}

func matchDueDailyReminder(line string, now time.Time, loc *time.Location) (string, bool) {
	m := dailyReminderRe.FindStringSubmatch(line)
	if len(m) < 3 || strings.Contains(line, "last:"+now.Format("2006-01-02")) {
		return "", false
	}
	hh, mm, ok := parseClockHHMM(m[1], m[2])
	if !ok {
		return "", false
	}
	sched := time.Date(now.Year(), now.Month(), now.Day(), hh, mm, 0, 0, loc)
	if now.Before(sched) || !now.Before(sched.Add(dailyReminderWindow)) {
		return "", false
	}
	return "daily " + m[1] + ":" + m[2], true
}

func parseClockHHMM(hStr, mStr string) (int, int, bool) {
	hh, err1 := strconv.Atoi(hStr)
	mm, err2 := strconv.Atoi(mStr)
	if err1 != nil || err2 != nil || hh < 0 || hh > 23 || mm < 0 || mm > 59 {
		return 0, 0, false
	}
	return hh, mm, true
}

type chatDigest struct {
	key   string
	lines []string
}

// digestThreads formats a compact cross-chat summary of the last 36 hours for
// the 2:30 AM consolidation pass. Each chat with recent messages receives an
// equal share of the remaining byte budget (with unused bytes rolling forward
// to later chats) so one high-volume chat cannot starve quieter chats, and
// every section trims strictly on whole-line boundaries.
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

func loadOptionalText(path string) string {
	b, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	return string(b)
}
