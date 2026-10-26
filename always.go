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
	alwaysContextMaxBytes = 64000
	alwaysWriteMaxBytes   = 128000
	maxAlwaysEdits        = 20
)

const defaultAlwaysMarkdown = `# Standing instructions

Chandra loads this file on every turn. Change a passage with edit_always.
`

// AlwaysFile coordinates reading and editing ALWAYS.md safely across concurrent chats.
type AlwaysFile struct {
	mu   sync.Mutex
	path string
}

func NewAlwaysFile(path string) *AlwaysFile {
	return &AlwaysFile{path: path}
}

func (a *AlwaysFile) Ensure() error {
	if a == nil || a.path == "" {
		return nil
	}
	_, err := os.Stat(a.path)
	if err == nil {
		return nil
	}
	if !os.IsNotExist(err) {
		return err
	}
	return atomicWriteFile(a.path, []byte(defaultAlwaysMarkdown), 0600)
}

func (a *AlwaysFile) Load() string {
	if a == nil || a.path == "" {
		return ""
	}
	return loadAlways(a.path)
}

func (a *AlwaysFile) Edit(edits []alwaysEdit) (string, error) {
	if a == nil || a.path == "" {
		return "", fmt.Errorf("no file configured")
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	b, err := os.ReadFile(a.path)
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
	if err := atomicWriteFile(a.path, []byte(next), 0600); err != nil {
		return "", err
	}
	return "ALWAYS.md updated. It will be loaded on the next message.", nil
}

func ensureAlwaysMarkdown(path string) error {
	return NewAlwaysFile(path).Ensure()
}

func loadAlways(path string) string {
	b, err := os.ReadFile(path)
	if err != nil || len(b) == 0 {
		return ""
	}
	s := string(b)
	if len(s) > alwaysContextMaxBytes {
		note := "\n\n… (ALWAYS.md truncated for context size)\n"
		s = s[:alwaysContextMaxBytes-len(note)] + note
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
	editTimes
)

type alwaysSpan struct {
	start int
	end   int
	text  string
}

func registerAlwaysTools(r *Registry, path string) error {
	file := NewAlwaysFile(path)
	if err := r.Register(Tool{
		Name:        "read_always",
		Description: "Read ALWAYS.md. The full file is already in <always> in the system prompt at the start of every turn, so only call this after an edit_always in the same turn.",
		Parameters:  optionalProps(),
		Handler: func(ctx context.Context, args map[string]any) (string, error) {
			if err := ctx.Err(); err != nil {
				return "", err
			}
			s := file.Load()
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
		Description: "Change ALWAYS.md. Copy old_text verbatim from the <always> block in the system prompt—never guess from memory. " +
			"old_text must appear once unless times is set. " +
			"times is how many matches to replace from the start. -1 replaces every match. " +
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
			return file.Edit(edits)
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
		times, hasTimes, err := editInt(m, "times")
		if err != nil {
			return nil, fmt.Errorf("change %d: %w", i+1, err)
		}
		if hasTimes && times == -1 {
			edit.mode = editAll
		} else if hasTimes {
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
				return "", fmt.Errorf("change %d cannot use times when appending", i+1)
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
	case editTimes:
		if edit.count > len(hits) {
			return nil, fmt.Errorf("change %d asked for %d replacements but found %d", n, edit.count, len(hits))
		}
		return hits[:edit.count], nil
	default:
		if len(hits) != 1 {
			return nil, fmt.Errorf("change %d matched %d times; set times, or -1 for all: %s", n, len(hits), quoteForError(edit.old))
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
