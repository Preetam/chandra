package main

import (
	"context"
	"fmt"
	"os"
	"sort"
	"strings"
	"sync"
	"unicode/utf8"
)

const (
	alwaysContextMaxBytes = 32000
	alwaysWriteMaxBytes   = 64000
	maxAlwaysEdits        = 20
)

const defaultAlwaysMarkdown = `# Standing instructions

Chandra loads this file on every turn. Change a passage with edit_always.
`

// alwaysMu keeps a read-modify-write of ALWAYS.md in one piece.
// Two chats can edit during the same moment.
var alwaysMu sync.Mutex

func ensureAlwaysMarkdown(path string) error {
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
	return atomicWriteFile(path, []byte(defaultAlwaysMarkdown), 0600)
}

func loadAlways(path string) string {
	b, err := os.ReadFile(path)
	if err != nil || len(b) == 0 {
		return ""
	}
	s := string(b)
	if len(s) > alwaysContextMaxBytes {
		s = s[:alwaysContextMaxBytes] + "\n\n… (ALWAYS.md truncated for context size)\n"
	}
	return s
}

type alwaysEdit struct {
	old   string
	new   string
	mode  editPick
	count int
}

// editPick chooses which matches of old_text are replaced.
// The default requires the text to appear once.
type editPick int

const (
	editOnce editPick = iota
	editAll
	editIndex
	editTimes
)

type alwaysSpan struct {
	start int
	end   int
	text  string
}

func registerAlwaysTools(r *Registry, path string) error {
	if err := r.Register(Tool{
		Name:        "read_always",
		Description: "Read ALWAYS.md, the standing instructions loaded on every turn.",
		Parameters:  optionalProps(),
		Handler: func(ctx context.Context, args map[string]any) (string, error) {
			if err := ctx.Err(); err != nil {
				return "", err
			}
			s := loadAlways(path)
			if s == "" {
				return "(empty)", nil
			}
			return s, nil
		},
	}); err != nil {
		return err
	}
	return r.Register(Tool{
		Name: "edit_always",
		Description: "Change ALWAYS.md. old_text must appear once unless index or times is set. " +
			"index chooses one match, starting at 0. times chooses how many matches from the start. -1 for either replaces every match. " +
			"An empty new_text removes the passage. An empty old_text appends new_text, including on an empty file. " +
			"The edit is loaded on the next message.",
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"changes": map[string]any{
					"type":        "array",
					"description": "Replacements to apply together. Each old_text is matched against the current file.",
					"items": map[string]any{
						"type": "object",
						"properties": map[string]any{
							"old_text": map[string]any{"type": "string", "description": "Exact text. Empty appends new_text to the end."},
							"new_text": map[string]any{"type": "string", "description": "Replacement. Empty removes the matched text."},
							"index":    map[string]any{"type": "integer", "description": "Which match to replace, starting at 0. -1 replaces every match."},
							"times":    map[string]any{"type": "integer", "description": "How many matches to replace from the start. -1 replaces every match."},
						},
						"required": []string{"old_text", "new_text"},
					},
				},
			},
			"required": []string{"changes"},
		},
		Handler: func(ctx context.Context, args map[string]any) (string, error) {
			if err := ctx.Err(); err != nil {
				return "", err
			}
			edits, err := parseAlwaysEdits(args)
			if err != nil {
				return "", err
			}
			alwaysMu.Lock()
			defer alwaysMu.Unlock()
			b, err := os.ReadFile(path)
			if err != nil && !os.IsNotExist(err) {
				return "", err
			}
			next, err := applyAlwaysEdits(string(b), edits)
			if err != nil {
				return "", err
			}
			if len(next) > alwaysWriteMaxBytes {
				return "", fmt.Errorf("ALWAYS.md would be too large")
			}
			if next == string(b) {
				return "ALWAYS.md already had that text.", nil
			}
			if err := atomicWriteFile(path, []byte(next), 0600); err != nil {
				return "", err
			}
			return "ALWAYS.md updated. It will be loaded on the next message.", nil
		},
	})
}

func parseAlwaysEdits(args map[string]any) ([]alwaysEdit, error) {
	raw, ok := args["changes"].([]any)
	if !ok || len(raw) == 0 {
		return nil, fmt.Errorf("changes is required")
	}
	if len(raw) > maxAlwaysEdits {
		return nil, fmt.Errorf("too many changes")
	}
	out := make([]alwaysEdit, 0, len(raw))
	for i, item := range raw {
		m, ok := item.(map[string]any)
		if !ok {
			return nil, fmt.Errorf("change %d must be an object", i+1)
		}
		old, okOld := m["old_text"].(string)
		newText, okNew := m["new_text"].(string)
		if !okOld || !okNew {
			return nil, fmt.Errorf("change %d needs old_text and new_text", i+1)
		}
		edit := alwaysEdit{old: old, new: newText}
		index, hasIndex, err := editInt(m, "index")
		if err != nil {
			return nil, fmt.Errorf("change %d: %w", i+1, err)
		}
		times, hasTimes, err := editInt(m, "times")
		if err != nil {
			return nil, fmt.Errorf("change %d: %w", i+1, err)
		}
		if hasIndex && hasTimes {
			return nil, fmt.Errorf("change %d has both index and times", i+1)
		}
		switch {
		case hasIndex && index == -1, hasTimes && times == -1:
			edit.mode = editAll
		case hasIndex:
			if index < 0 {
				return nil, fmt.Errorf("change %d index must be at least 0, or -1 for all", i+1)
			}
			edit.mode = editIndex
			edit.count = index
		case hasTimes:
			if times < 1 {
				return nil, fmt.Errorf("change %d times must be at least 1, or -1 for all", i+1)
			}
			edit.mode = editTimes
			edit.count = times
		}
		out = append(out, edit)
	}
	return out, nil
}

// applyAlwaysEdits checks every replacement against the same text, then applies them together.
// A miss, a repeated match, or an overlap returns an error and the caller must not write.
func applyAlwaysEdits(current string, edits []alwaysEdit) (string, error) {
	spans := make([]alwaysSpan, 0, len(edits))
	var appended []string
	for i, edit := range edits {
		if edit.old == "" {
			if edit.mode != editOnce {
				return "", fmt.Errorf("change %d cannot use index or times when appending", i+1)
			}
			if edit.new == "" {
				return "", fmt.Errorf("change %d is empty", i+1)
			}
			appended = append(appended, edit.new)
			continue
		}
		hits := matchStarts(current, edit.old)
		if len(hits) == 0 {
			return "", fmt.Errorf("change %d was not found: %s", i+1, quoteForError(edit.old))
		}
		chosen, err := chooseMatches(hits, edit, i+1)
		if err != nil {
			return "", err
		}
		for _, start := range chosen {
			spans = append(spans, alwaysSpan{start: start, end: start + len(edit.old), text: edit.new})
		}
	}
	sort.Slice(spans, func(i, j int) bool { return spans[i].start < spans[j].start })
	for i := 1; i < len(spans); i++ {
		if spans[i].start < spans[i-1].end {
			return "", fmt.Errorf("changes overlap; edit those passages separately")
		}
	}
	next := current
	for i := len(spans) - 1; i >= 0; i-- {
		sp := spans[i]
		next = next[:sp.start] + sp.text + next[sp.end:]
	}
	for _, extra := range appended {
		next += extra
	}
	return next, nil
}

func matchStarts(s, sub string) []int {
	var starts []int
	from := 0
	for from <= len(s) {
		i := strings.Index(s[from:], sub)
		if i < 0 {
			return starts
		}
		start := from + i
		starts = append(starts, start)
		from = start + len(sub)
	}
	return starts
}

func chooseMatches(hits []int, edit alwaysEdit, n int) ([]int, error) {
	switch edit.mode {
	case editAll:
		return hits, nil
	case editIndex:
		if edit.count >= len(hits) {
			return nil, fmt.Errorf("change %d index %d is out of range; %d matches", n, edit.count, len(hits))
		}
		return []int{hits[edit.count]}, nil
	case editTimes:
		if edit.count > len(hits) {
			return nil, fmt.Errorf("change %d asked for %d replacements but found %d", n, edit.count, len(hits))
		}
		return hits[:edit.count], nil
	default:
		if len(hits) != 1 {
			return nil, fmt.Errorf("change %d matched %d times; set index or times, or -1 for all: %s", n, len(hits), quoteForError(edit.old))
		}
		return hits, nil
	}
}

func editInt(m map[string]any, key string) (int, bool, error) {
	v, ok := m[key]
	if !ok || v == nil {
		return 0, false, nil
	}
	f, ok := v.(float64)
	if !ok || f != float64(int(f)) {
		return 0, false, fmt.Errorf("%s must be an integer", key)
	}
	return int(f), true, nil
}

func quoteForError(s string) string {
	const max = 80
	if utf8.RuneCountInString(s) > max {
		r := []rune(s)
		s = string(r[:max]) + "…"
	}
	return fmt.Sprintf("%q", s)
}
