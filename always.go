package main

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"unicode/utf8"
)

const (
	standingContextMaxBytes = 64000
	standingWriteMaxBytes   = 128000
	maxStandingEdits        = 20
)

const defaultPersonaMarkdown = `# Persona

Household tone, formatting, language preferences, and people context. Loaded on every turn.
Change a passage with edit_persona only when the user updates a standing preference or rule.
`

const defaultMemoryMarkdown = `# Memory

Sourced household facts, confirmed dates, lists, and user-stated tasks. Loaded on every turn.
Every entry must come from what a user stated or a requested tool result, with source and date (e.g. [Preetam, Dec 9]). Never store guesses, hypothetical plans, or synthetic deadlines here. Update with edit_memory.
`

// MarkdownFile coordinates reading and editing a standing markdown file safely across concurrent chats.
type MarkdownFile struct {
	mu   sync.Mutex
	path string
	name string
}

func NewMarkdownFile(path string) *MarkdownFile {
	name := filepath.Base(path)
	if name == "" || name == "." {
		name = "file"
	}
	return &MarkdownFile{path: path, name: name}
}

func (f *MarkdownFile) Ensure(defaultContent string) error {
	if f == nil || f.path == "" {
		return nil
	}
	_, err := os.Stat(f.path)
	if err == nil {
		return nil
	}
	if !os.IsNotExist(err) {
		return err
	}
	return atomicWriteFile(f.path, []byte(defaultContent), 0600)
}

func (f *MarkdownFile) Load() string {
	if f == nil || f.path == "" {
		return ""
	}
	return loadMarkdownFile(f.path, f.name)
}

func (f *MarkdownFile) Edit(edits []standingEdit) (string, error) {
	if f == nil || f.path == "" {
		return "", fmt.Errorf("no file configured")
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	b, err := os.ReadFile(f.path)
	if err != nil && !os.IsNotExist(err) {
		return "", err
	}
	next, err := applyStandingEdits(string(b), edits)
	if err != nil {
		return "", err
	}
	if len(next) > standingWriteMaxBytes {
		return "", fmt.Errorf("%s would be too large", f.name)
	}
	if next == string(b) {
		return fmt.Sprintf("%s already had that text.", f.name), nil
	}
	if err := atomicWriteFile(f.path, []byte(next), 0600); err != nil {
		return "", err
	}
	return fmt.Sprintf("%s updated. It will be loaded on the next message.", f.name), nil
}

func ensurePersonaMarkdown(path string) error {
	return NewMarkdownFile(path).Ensure(defaultPersonaMarkdown)
}

func ensureMemoryMarkdown(path string) error {
	return NewMarkdownFile(path).Ensure(defaultMemoryMarkdown)
}

func loadPersona(path string) string {
	return loadMarkdownFile(path, "PERSONA.md")
}

func loadMemory(path string) string {
	return loadMarkdownFile(path, "MEMORY.md")
}

func loadMarkdownFile(path, label string) string {
	if path == "" {
		return ""
	}
	b, err := os.ReadFile(path)
	if err != nil || len(b) == 0 {
		return ""
	}
	s := string(b)
	if len(s) > standingContextMaxBytes {
		note := fmt.Sprintf("\n\n… (%s truncated for context size)\n", label)
		s = s[:standingContextMaxBytes-len(note)] + note
	}
	return s
}

type standingEdit struct {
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

type standingSpan struct {
	start int
	end   int
	text  string
}

func editChangesSchema(fileLabel string) map[string]any {
	return map[string]any{
		"type": "object",
		"properties": map[string]any{
			"changes": map[string]any{
				"type":        "array",
				"description": fmt.Sprintf("Replacements to apply to %s together. Each old_text is matched against the current file.", fileLabel),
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
	}
}

func registerMemoryTools(r *Registry, personaPath, memoryPath string) error {
	personaFile := NewMarkdownFile(personaPath)
	memoryFile := NewMarkdownFile(memoryPath)

	if err := r.Register(Tool{
		Name:        "read_memory",
		Description: "Read MEMORY.md. The full file is already in the <memory> block immediately before the message being answered, so only call this after an edit_memory in the same turn.",
		Parameters:  optionalProps(),
		Handler: func(ctx context.Context, args map[string]any) (string, error) {
			if err := ctx.Err(); err != nil {
				return "", err
			}
			s := memoryFile.Load()
			if s == "" {
				return "(empty)", nil
			}
			return s, nil
		},
	}); err != nil {
		return err
	}

	if err := r.Register(Tool{
		Name: "edit_memory",
		Description: "Change MEMORY.md. Only record facts, confirmed dates, or tasks a user actually stated or a requested tool returned—include source and date (e.g. [Preetam, Dec 9]). Never write hypothetical plans, inferred deadlines, or heartbeat scripts. Copy old_text verbatim from the <memory> block immediately before the message being answered—never guess from memory. " +
			"old_text must appear once unless times is set. " +
			"times is how many matches to replace from the start. -1 replaces every match. " +
			"An empty new_text removes the passage. An empty old_text appends new_text, including on an empty file. " +
			"The edit is loaded on the next message.",
		Parameters: editChangesSchema("MEMORY.md"),
		Handler: func(ctx context.Context, args map[string]any) (string, error) {
			if err := ctx.Err(); err != nil {
				return "", err
			}
			edits, err := parseStandingEdits(args)
			if err != nil {
				return "", err
			}
			return memoryFile.Edit(edits)
		},
	}); err != nil {
		return err
	}

	if err := r.Register(Tool{
		Name:        "read_persona",
		Description: "Read PERSONA.md. The full file is already in <persona> in the system prompt at the start of every turn, so only call this after an edit_persona in the same turn.",
		Parameters:  optionalProps(),
		Handler: func(ctx context.Context, args map[string]any) (string, error) {
			if err := ctx.Err(); err != nil {
				return "", err
			}
			s := personaFile.Load()
			if s == "" {
				return "(empty)", nil
			}
			return s, nil
		},
	}); err != nil {
		return err
	}

	return r.Register(Tool{
		Name: "edit_persona",
		Description: "Change PERSONA.md (standing identity, tone, communication rules, and permanent people context). " +
			"Only call this when the user explicitly sets or changes a standing preference or rule. " +
			"Copy old_text verbatim from <persona> in the system prompt.",
		Parameters: editChangesSchema("PERSONA.md"),
		Handler: func(ctx context.Context, args map[string]any) (string, error) {
			if err := ctx.Err(); err != nil {
				return "", err
			}
			edits, err := parseStandingEdits(args)
			if err != nil {
				return "", err
			}
			return personaFile.Edit(edits)
		},
	})
}

func isStandingToolName(name string) bool {
	switch name {
	case "edit_memory", "read_memory", "edit_persona", "read_persona":
		return true
	default:
		return false
	}
}

func parseStandingEdits(args map[string]any) ([]standingEdit, error) {
	raw, ok := args["changes"].([]any)
	if !ok || len(raw) == 0 {
		return nil, fmt.Errorf("changes is required")
	}
	if len(raw) > maxStandingEdits {
		return nil, fmt.Errorf("too many changes")
	}
	out := make([]standingEdit, 0, len(raw))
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
		edit := standingEdit{old: old, new: newText}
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

// applyStandingEdits checks every replacement against the same text, then applies them together.
// A miss, a repeated match, or an overlap returns an error and the caller must not write.
func applyStandingEdits(current string, edits []standingEdit) (string, error) {
	spans := make([]standingSpan, 0, len(edits))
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
			spans = append(spans, standingSpan{start: start, end: start + len(edit.old), text: edit.new})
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

func chooseMatches(hits []int, edit standingEdit, n int) ([]int, error) {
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
