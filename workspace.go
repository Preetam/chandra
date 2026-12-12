package main

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
)

const (
	standingContextMaxBytes = 64_000
	workspaceWriteMaxBytes  = 128_000
)

const defaultPersonaMarkdown = `# Persona

Household tone, formatting, language preferences, and people context. Loaded on every turn.
Change with edit_file only when the user updates a standing preference.
`

const defaultMemoryMarkdown = `# Memory

Compact active board of confirmed household facts, upcoming dates, open items, and pointers to detail files under notes/.
Every date, trip, or task must come from what a user stated or a requested tool returned, tagged with [who, date]. Never store hypothetical plans or synthetic deadlines.
`

// WorkspaceStore provides concurrent-safe access to the agent's unstructured
// markdown workspace (PERSONA.md, MEMORY.md, and notes/).
type WorkspaceStore interface {
	LoadPersona() string
	LoadMemory() string
	Load(rel string) string
	Notes() []string
	List(dir string) (string, error)
	Write(rel, content string) (string, error)
	Edit(rel, oldText, newText string) (string, error)
	RegisterTools(r *Registry) error
}

// Workspace is the filesystem-backed WorkspaceStore rooted at a data directory.
type Workspace struct {
	root string
	mu   sync.Mutex
}

// NewWorkspace creates a Workspace rooted at root.
func NewWorkspace(root string) *Workspace {
	return &Workspace{root: filepath.Clean(root)}
}

// EnsureDefaults seeds PERSONA.md and MEMORY.md if they do not exist yet.
func (w *Workspace) EnsureDefaults() error {
	if err := ensureFile(filepath.Join(w.root, "PERSONA.md"), defaultPersonaMarkdown); err != nil {
		return err
	}
	return ensureFile(filepath.Join(w.root, "MEMORY.md"), defaultMemoryMarkdown)
}

// LoadPersona returns the raw contents of PERSONA.md, truncated to
// standingContextMaxBytes if needed.
func (w *Workspace) LoadPersona() string {
	return loadMarkdownFile(filepath.Join(w.root, "PERSONA.md"), "PERSONA.md")
}

// LoadMemory returns the raw contents of MEMORY.md, truncated to
// standingContextMaxBytes if needed.
func (w *Workspace) LoadMemory() string {
	return loadMarkdownFile(filepath.Join(w.root, "MEMORY.md"), "MEMORY.md")
}

// Load returns the raw contents of a workspace-relative markdown file.
func (w *Workspace) Load(rel string) string {
	return loadMarkdownFile(filepath.Join(w.root, filepath.FromSlash(rel)), rel)
}

// Notes returns sorted relative paths (e.g. "notes/groceries.md") for all files
// under <root>/notes/.
func (w *Workspace) Notes() []string {
	if w == nil || w.root == "" {
		return nil
	}
	var out []string
	w.walkSub("notes", func(rel string, _ fs.DirEntry) {
		out = append(out, rel)
	})
	slices.Sort(out)
	return out
}

// List returns a formatted listing of visible workspace files (PERSONA.md,
// MEMORY.md, notes/*, inbox/*), optionally filtered to a relative subdirectory.
func (w *Workspace) List(dir string) (string, error) {
	cleanDir, err := cleanRelDir(dir)
	if err != nil {
		return "", err
	}

	var entries []string
	for _, top := range []string{"PERSONA.md", "MEMORY.md"} {
		if cleanDir != "" && cleanDir != top {
			continue
		}
		if fi, err := os.Stat(filepath.Join(w.root, top)); err == nil && !fi.IsDir() {
			entries = append(entries, fmt.Sprintf("%s (%d bytes)", top, fi.Size()))
		}
	}

	for _, sub := range []string{"notes", "inbox"} {
		if cleanDir != "" && cleanDir != sub && !strings.HasPrefix(cleanDir, sub+"/") {
			continue
		}
		start := sub
		if strings.HasPrefix(cleanDir, sub+"/") {
			start = cleanDir
		}
		w.walkSub(start, func(rel string, d fs.DirEntry) {
			if info, err := d.Info(); err == nil {
				entries = append(entries, fmt.Sprintf("%s (%d bytes)", rel, info.Size()))
			}
		})
	}

	slices.Sort(entries)
	if len(entries) == 0 {
		return "(empty)", nil
	}
	return strings.Join(entries, "\n"), nil
}

// Write creates or overwrites a writable workspace file atomically.
func (w *Workspace) Write(rel, content string) (string, error) {
	abs, clean, err := w.resolveWritable(rel)
	if err != nil {
		return "", err
	}
	if len(content) > workspaceWriteMaxBytes {
		return "", fmt.Errorf("%s would be too large", clean)
	}
	w.mu.Lock()
	defer w.mu.Unlock()

	if err := os.MkdirAll(filepath.Dir(abs), 0o755); err != nil {
		return "", err
	}
	if err := atomicWriteFile(abs, []byte(content), 0o600); err != nil {
		return "", err
	}
	return fmt.Sprintf("Wrote %s (%d bytes).", clean, len(content)), nil
}

// Edit replaces a unique substring in a writable workspace file (or appends
// when oldText is empty).
func (w *Workspace) Edit(rel, oldText, newText string) (string, error) {
	abs, clean, err := w.resolveWritable(rel)
	if err != nil {
		return "", err
	}
	if oldText == "" && newText == "" {
		return "", errors.New("old_text and new_text cannot both be empty")
	}
	w.mu.Lock()
	defer w.mu.Unlock()

	b, err := os.ReadFile(abs)
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return "", err
	}
	cur := string(b)

	var next string
	if oldText == "" {
		next = cur + newText
	} else {
		switch n := strings.Count(cur, oldText); {
		case n == 0:
			return "", fmt.Errorf("old_text not found in %s", clean)
		case n > 1:
			return "", fmt.Errorf("old_text matched %d times in %s; include more context", n, clean)
		default:
			next = strings.Replace(cur, oldText, newText, 1)
		}
	}
	if len(next) > workspaceWriteMaxBytes {
		return "", fmt.Errorf("%s would be too large", clean)
	}
	if next == cur {
		return fmt.Sprintf("%s already had that text.", clean), nil
	}
	if err := os.MkdirAll(filepath.Dir(abs), 0o755); err != nil {
		return "", err
	}
	if err := atomicWriteFile(abs, []byte(next), 0o600); err != nil {
		return "", err
	}
	return fmt.Sprintf("Updated %s (%d bytes).", clean, len(next)), nil
}

// RegisterTools adds list_files, write_file, and edit_file to r.
func (w *Workspace) RegisterTools(r *Registry) error {
	tools := []Tool{
		{
			Name:        "list_files",
			Description: "List files in the workspace (PERSONA.md, MEMORY.md, notes/*, inbox/*). Pass an optional dir such as \"notes\" or \"inbox\".",
			Parameters:  optionalProps(prop("dir", "string", "Optional subdirectory relative to the data directory")),
			Handler: func(ctx context.Context, args map[string]any) (string, error) {
				if err := ctx.Err(); err != nil {
					return "", err
				}
				return w.List(stringArg(args, "dir"))
			},
		},
		{
			Name: "write_file",
			Description: "Create or overwrite a markdown file in the workspace (MEMORY.md, PERSONA.md, or notes/<name>.md). " +
				"Only store user-stated facts, confirmed dates, lists, or requested tool results tagged with [who, date].",
			Parameters: requiredProps(
				prop("path", "string", "Relative path: MEMORY.md, PERSONA.md, or notes/<name>.md"),
				prop("content", "string", "Full file content"),
			),
			Handler: func(ctx context.Context, args map[string]any) (string, error) {
				if err := ctx.Err(); err != nil {
					return "", err
				}
				return w.Write(stringArg(args, "path"), stringArg(args, "content"))
			},
		},
		{
			Name: "edit_file",
			Description: "Replace an exact substring in MEMORY.md, PERSONA.md, or notes/<name>.md. " +
				"Copy old_text verbatim from the raw file text so it matches once. Empty old_text appends new_text; empty new_text removes old_text.",
			Parameters: requiredProps(
				prop("path", "string", "Relative path: MEMORY.md, PERSONA.md, or notes/<name>.md"),
				prop("old_text", "string", "Exact text to replace (empty to append)"),
				prop("new_text", "string", "Replacement text (empty to remove)"),
			),
			Handler: func(ctx context.Context, args map[string]any) (string, error) {
				if err := ctx.Err(); err != nil {
					return "", err
				}
				return w.Edit(stringArg(args, "path"), stringArg(args, "old_text"), stringArg(args, "new_text"))
			},
		},
	}
	for _, t := range tools {
		if err := r.Register(t); err != nil {
			return err
		}
	}
	return nil
}

// resolveWritable ensures the agent can only write/edit PERSONA.md, MEMORY.md,
// or files under notes/. Internal files (state.json, HEARTBEAT.md, backups/,
// inbox/) stay protected.
func (w *Workspace) resolveWritable(rel string) (abs, clean string, err error) {
	rel = strings.TrimSpace(rel)
	if rel == "" {
		return "", "", errors.New("path is required")
	}
	if filepath.IsAbs(rel) {
		return "", "", errors.New("path must be relative to the data directory")
	}
	clean = filepath.ToSlash(filepath.Clean(rel))
	if clean == "." || clean == ".." || strings.HasPrefix(clean, "../") {
		return "", "", errors.New("path escapes the workspace")
	}
	if clean != "MEMORY.md" && clean != "PERSONA.md" && (!strings.HasPrefix(clean, "notes/") || clean == "notes/") {
		return "", "", fmt.Errorf("can only write MEMORY.md, PERSONA.md, or files under notes/ (got %q)", rel)
	}
	abs = filepath.Clean(filepath.Join(w.root, filepath.FromSlash(clean)))
	if !pathWithin(w.root, abs) {
		return "", "", errors.New("path escapes the workspace")
	}
	return abs, clean, nil
}

func (w *Workspace) walkSub(sub string, visit func(rel string, d fs.DirEntry)) {
	target := filepath.Join(w.root, filepath.FromSlash(sub))
	if _, err := os.Stat(target); err != nil {
		return
	}
	_ = filepath.WalkDir(target, func(p string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			if d != nil && d.IsDir() {
				return filepath.SkipDir
			}
			return walkErr
		}
		if d.IsDir() || strings.HasPrefix(d.Name(), ".") {
			return nil
		}
		if rel, err := filepath.Rel(w.root, p); err == nil {
			visit(filepath.ToSlash(rel), d)
		}
		return nil
	})
}

func cleanRelDir(dir string) (string, error) {
	dir = strings.TrimSpace(dir)
	if dir == "" || dir == "." {
		return "", nil
	}
	if filepath.IsAbs(dir) {
		return "", errors.New("dir must be relative to the data directory")
	}
	clean := filepath.ToSlash(filepath.Clean(dir))
	if clean == ".." || strings.HasPrefix(clean, "../") {
		return "", errors.New("dir escapes the workspace")
	}
	return clean, nil
}

func ensureFile(path, defaultContent string) error {
	if path == "" {
		return nil
	}
	if _, err := os.Stat(path); err == nil {
		return nil
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	return atomicWriteFile(path, []byte(defaultContent), 0o600)
}

func loadMarkdownFile(path, label string) string {
	if path == "" {
		return ""
	}
	b, err := os.ReadFile(path)
	if err != nil || len(b) == 0 {
		return ""
	}
	if len(b) > standingContextMaxBytes {
		b = trimToValidUTF8(b[:standingContextMaxBytes])
		return string(b) + fmt.Sprintf("\n\n… (%s truncated to %d bytes; call read_file to inspect)", label, standingContextMaxBytes)
	}
	return string(b)
}

// isWorkspaceToolName reports tools that only maintain the markdown workspace.
// Their tool rounds are stripped from state.json transcripts after a turn
// finishes because MEMORY.md and notes/ are live on disk.
func isWorkspaceToolName(name string) bool {
	switch name {
	case "list_files", "write_file", "edit_file":
		return true
	default:
		return false
	}
}
