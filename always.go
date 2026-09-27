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
	old string
	new string
}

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
		Description: "Change ALWAYS.md. Each old_text must appear once. An empty new_text removes that passage. " +
			"An empty old_text appends new_text, which is also how to fill an empty file. " +
			"A small change does not need the rest of the file. The edit is loaded on the next message.",
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"changes": map[string]any{
					"type":        "array",
					"description": "Replacements to apply together. Each old_text is matched against the current file.",
					"items": map[string]any{
						"type": "object",
						"properties": map[string]any{
							"old_text": map[string]any{"type": "string", "description": "Exact text that appears once. Empty appends new_text to the end."},
							"new_text": map[string]any{"type": "string", "description": "Replacement. Empty removes old_text. With an empty old_text, this is appended."},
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
		out = append(out, alwaysEdit{old: old, new: newText})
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
			if edit.new == "" {
				return "", fmt.Errorf("change %d is empty", i+1)
			}
			appended = append(appended, edit.new)
			continue
		}
		n := strings.Count(current, edit.old)
		if n == 0 {
			return "", fmt.Errorf("change %d was not found: %s", i+1, quoteForError(edit.old))
		}
		if n != 1 {
			return "", fmt.Errorf("change %d matched %d times; include more surrounding text: %s", i+1, n, quoteForError(edit.old))
		}
		start := strings.Index(current, edit.old)
		spans = append(spans, alwaysSpan{start: start, end: start + len(edit.old), text: edit.new})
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

func quoteForError(s string) string {
	const max = 80
	if utf8.RuneCountInString(s) > max {
		r := []rune(s)
		s = string(r[:max]) + "…"
	}
	return fmt.Sprintf("%q", s)
}
