package main

import (
	"bufio"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"
)

const (
	alwaysContextMaxBytes = 32000
	alwaysReadMaxBytes    = 64000
	searchMaxBytes        = 12000
)

const defaultAlwaysMarkdown = `# Standing instructions

Chandra reads this file on every message. Edit here or use write_always.

- Tone: plain, concise. Avoid emoji unless the user uses them.
- Times: use the user’s preferred form when they specify it.
- Replies: after tools, always send a short confirmation—never leave the final reply empty.

`

func ensureAlwaysMarkdown(layout DataLayout) error {
	if layout.AlwaysMD == "" {
		return nil
	}
	_, err := os.Stat(layout.AlwaysMD)
	if err == nil {
		return nil
	}
	if !os.IsNotExist(err) {
		return err
	}
	return atomicWriteFile(layout.AlwaysMD, []byte(defaultAlwaysMarkdown), 0600)
}

func dailyPath(layout DataLayout, date string) string {
	return filepath.Join(layout.MemoriesDaily, date+".md")
}

func weeklyPath(layout DataLayout, year, week int) string {
	return filepath.Join(layout.MemoriesWeekly, fmt.Sprintf("%d-W%02d.md", year, week))
}

func loadMemoryContext(layout DataLayout) string {
	now := time.Now().In(loadTimezone())
	today := now.Format("2006-01-02")
	yesterday := now.AddDate(0, 0, -1).Format("2006-01-02")
	var parts []string
	for _, d := range []string{today, yesterday} {
		b, err := os.ReadFile(dailyPath(layout, d))
		if err == nil && len(b) > 0 {
			parts = append(parts, "## "+d+"\n"+string(b))
		}
	}
	if len(parts) == 0 {
		return ""
	}
	return "Daily memory (today and yesterday):\n\n" + strings.Join(parts, "\n\n")
}

func loadAlwaysContext(layout DataLayout) string {
	b, err := os.ReadFile(layout.AlwaysMD)
	if err != nil || len(b) == 0 {
		return ""
	}
	s := strings.TrimSpace(string(b))
	if len(s) > alwaysContextMaxBytes {
		s = s[:alwaysContextMaxBytes] + "\n\n… (ALWAYS.md truncated for context size)\n"
	}
	return "Standing instructions (ALWAYS.md):\n\n" + s
}

func loadFullMemoryContext(layout DataLayout) string {
	var blocks []string
	if a := loadAlwaysContext(layout); a != "" {
		blocks = append(blocks, a)
	}
	if d := loadMemoryContext(layout); d != "" {
		blocks = append(blocks, d)
	}
	return strings.Join(blocks, "\n\n")
}

func atomicWriteFile(path string, data []byte, perm os.FileMode) error {
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, data, perm); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

func readAlwaysMarkdown(path string) (string, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return "(file does not exist yet; you can write_always to create it)\n", nil
		}
		return "", err
	}
	s := string(b)
	if len(s) > alwaysReadMaxBytes {
		s = s[:alwaysReadMaxBytes] + "\n… (truncated)\n"
	}
	return s, nil
}

func writeAlwaysMarkdown(path, content string) error {
	return atomicWriteFile(path, []byte(content), 0600)
}

func appendAlwaysMarkdown(path, addition string) error {
	addition = strings.TrimSpace(addition)
	if addition == "" {
		return errors.New("addition is empty")
	}

	var base []byte
	switch b, err := os.ReadFile(path); {
	case err == nil:
		base = b
	case os.IsNotExist(err):
		base = []byte(strings.TrimSpace(defaultAlwaysMarkdown))
		if len(base) > 0 {
			base = append(base, '\n')
		}
	default:
		return err
	}

	ts := time.Now().In(loadTimezone()).Format("2006-01-02 15:04 MST")
	block := fmt.Sprintf("\n### Learned (%s)\n%s\n", ts, addition)
	if len(base) > 0 && base[len(base)-1] != '\n' {
		base = append(base, '\n')
	}
	return atomicWriteFile(path, append(base, []byte(block)...), 0600)
}

func writeDailyMemoryFull(layout DataLayout, date, content string) string {
	date = strings.TrimSpace(date)
	if _, err := time.Parse("2006-01-02", date); err != nil {
		return "Invalid date (use YYYY-MM-DD): " + err.Error()
	}
	path := dailyPath(layout, date)
	if rel, err := filepath.Rel(layout.MemoriesDaily, path); err != nil || strings.Contains(rel, "..") {
		return "Invalid date path"
	}
	if err := atomicWriteFile(path, []byte(content), 0644); err != nil {
		return "Failed to write: " + err.Error()
	}
	return "Daily memory file " + date + ".md replaced."
}

func updateDailyMemory(layout DataLayout, content string) string {
	loc := loadTimezone()
	now := time.Now().In(loc)
	path := dailyPath(layout, now.Format("2006-01-02"))
	ts := now.Format("15:04")
	entry := fmt.Sprintf("\n## %s\n- %s\n", ts, content)

	f, err := os.OpenFile(path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0644)
	if err != nil {
		return "Failed to write memory: " + err.Error()
	}
	defer f.Close()

	if _, err := f.WriteString(entry); err != nil {
		return "Failed to write memory: " + err.Error()
	}
	return "Memory updated."
}

func readMemories(layout DataLayout, date, startDate, endDate string) string {
	var dates []string
	if date != "" {
		dates = []string{date}
	} else if startDate != "" && endDate != "" {
		s, err1 := time.Parse("2006-01-02", startDate)
		e, err2 := time.Parse("2006-01-02", endDate)
		if err1 != nil || err2 != nil {
			return "Invalid date range."
		}
		for d := s; !d.After(e); d = d.AddDate(0, 0, 1) {
			dates = append(dates, d.Format("2006-01-02"))
		}
	} else {
		return "Provide date (YYYY-MM-DD) or both start_date and end_date."
	}

	var parts []string
	for _, d := range dates {
		b, err := os.ReadFile(dailyPath(layout, d))
		if err != nil && !os.IsNotExist(err) {
			parts = append(parts, "## "+d+"\n(read error)")
			continue
		}
		if len(b) == 0 {
			parts = append(parts, "## "+d+"\n(no memory)")
		} else {
			parts = append(parts, "## "+d+"\n"+string(b))
		}
	}
	return strings.Join(parts, "\n\n")
}

func searchMemories(layout DataLayout, pattern string) string {
	re, err := regexp.Compile(pattern)
	if err != nil {
		return "Invalid regexp: " + err.Error()
	}

	var out strings.Builder
	n := 0
	for _, root := range []string{layout.MemoriesDaily, layout.MemoriesWeekly} {
		_ = filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
			if err != nil || d.IsDir() || !strings.HasSuffix(path, ".md") {
				return nil
			}
			b, err := os.ReadFile(path)
			if err != nil {
				return nil
			}
			rel, _ := filepath.Rel(layout.MemoriesRoot, path)
			sc := bufio.NewScanner(strings.NewReader(string(b)))
			line := 0
			for sc.Scan() {
				line++
				s := sc.Text()
				if re.MatchString(s) {
					fmt.Fprintf(&out, "%s:%d:%s\n", rel, line, s)
					n++
					if out.Len() > searchMaxBytes {
						out.WriteString("… (truncated)\n")
						return fs.SkipAll
					}
				}
			}
			return nil
		})
	}
	if n == 0 {
		return "No matches."
	}
	return out.String()
}

func previousWeekMonday(now time.Time, loc *time.Location) time.Time {
	t := now.In(loc)
	wd := int(t.Weekday())
	if wd == 0 {
		wd = 7
	}
	thisMon := time.Date(t.Year(), t.Month(), t.Day(), 0, 0, 0, 0, loc).AddDate(0, 0, -(wd - 1))
	return thisMon.AddDate(0, 0, -7)
}

// maybeRollupWeekly writes weekly markdown from daily files if missing.
// Concatenates daily bodies under date headings — no LLM.
func maybeRollupWeekly(layout DataLayout) (string, error) {
	loc := loadTimezone()
	now := time.Now().In(loc)
	prevMon := previousWeekMonday(now, loc)
	y, w := prevMon.ISOWeek()
	outPath := weeklyPath(layout, y, w)
	if _, err := os.Stat(outPath); err == nil {
		return "", nil
	}

	var days []string
	for i := 0; i < 7; i++ {
		days = append(days, prevMon.AddDate(0, 0, i).Format("2006-01-02"))
	}

	var sb strings.Builder
	fmt.Fprintf(&sb, "# Week %d-%02d (Mon %s – Sun %s)\n\n", y, w, days[0], days[6])
	for _, d := range days {
		b, _ := os.ReadFile(dailyPath(layout, d))
		if len(b) == 0 {
			continue
		}
		fmt.Fprintf(&sb, "## %s\n%s\n\n", d, string(b))
	}
	if sb.Len() < 80 {
		return "", nil
	}
	if err := atomicWriteFile(outPath, []byte(sb.String()), 0644); err != nil {
		return "", err
	}
	return fmt.Sprintf("%d-W%02d", y, w), nil
}
