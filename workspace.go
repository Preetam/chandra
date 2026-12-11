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
	workspaceWriteMaxBytes  = 128000
)

const defaultPersonaMarkdown = `# Persona

Household tone, formatting, language preferences, and people context. Loaded on every turn.
Change with edit_file only when the user updates a standing preference.
`

const defaultMemoryMarkdown = `# Memory

Compact active board of confirmed household facts, upcoming dates, open items, and pointers to detail files under notes/.
Every date, trip, or task must come from what a user stated or a requested tool returned, tagged with [who, date]. Never store hypothetical plans or synthetic deadlines.
`

// workspaceMu serializes writes/edits to workspace markdown files across
// concurrent live turns and the detached 2:30 AM maintenance pass.
var workspaceMu sync.Mutex

func ensurePersonaMarkdown(path string) error {
	return ensureMarkdownFile(path, defaultPersonaMarkdown)
}

func ensureMemoryMarkdown(path string) error {
	return ensureMarkdownFile(path, defaultMemoryMarkdown)
}

func ensureMarkdownFile(path, defaultContent string) error {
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
	return atomicWriteFile(path, []byte(defaultContent), 0o600)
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
	if len(b) > standingContextMaxBytes {
		b = trimUTF8Bytes(b, standingContextMaxBytes)
		return string(b) + fmt.Sprintf("\n\n… (%s truncated to %d bytes; call read_file to inspect)", label, standingContextMaxBytes)
	}
	return string(b)
}

func trimUTF8Bytes(b []byte, limit int) []byte {
	if len(b) <= limit {
		return b
	}
	b = b[:limit]
	for len(b) > 0 && !utf8.Valid(b) {
		b = b[:len(b)-1]
	}
	return b
}

// resolveWritableWorkspacePath ensures the agent can only write/edit
// PERSONA.md, MEMORY.md, or markdown/text files under notes/.
// Internal files (state.json, HEARTBEAT.md, backups/, inbox/) stay protected.
func resolveWritableWorkspacePath(root, rel string) (string, string, error) {
	rel = strings.TrimSpace(rel)
	if rel == "" {
		return "", "", fmt.Errorf("path is required")
	}
	if filepath.IsAbs(rel) {
		return "", "", fmt.Errorf("path must be relative to the data directory")
	}
	clean := filepath.ToSlash(filepath.Clean(rel))
	if clean == "." || clean == ".." || strings.HasPrefix(clean, "../") {
		return "", "", fmt.Errorf("path escapes the workspace")
	}
	allowed := clean == "MEMORY.md" || clean == "PERSONA.md" || (strings.HasPrefix(clean, "notes/") && clean != "notes/")
	if !allowed {
		return "", "", fmt.Errorf("can only write MEMORY.md, PERSONA.md, or files under notes/ (got %q)", rel)
	}
	abs := filepath.Clean(filepath.Join(root, filepath.FromSlash(clean)))
	if !pathWithin(filepath.Clean(root), abs) {
		return "", "", fmt.Errorf("path escapes the workspace")
	}
	return abs, clean, nil
}

// listWorkspaceNotes returns relative paths (e.g. "notes/groceries.md") for all
// files under <root>/notes/. Returns nil when no notes exist yet.
func listWorkspaceNotes(root string) []string {
	if root == "" {
		return nil
	}
	notesDir := filepath.Join(root, "notes")
	var out []string
	_ = filepath.WalkDir(notesDir, func(p string, d os.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if d.IsDir() {
			return nil
		}
		if strings.HasPrefix(d.Name(), ".") {
			return nil
		}
		rel, err := filepath.Rel(root, p)
		if err != nil {
			return nil
		}
		out = append(out, filepath.ToSlash(rel))
		return nil
	})
	sort.Strings(out)
	return out
}

func listWorkspaceFiles(root, dir string) (string, error) {
	dir = strings.TrimSpace(dir)
	cleanDir := ""
	if dir != "" && dir != "." {
		if filepath.IsAbs(dir) {
			return "", fmt.Errorf("dir must be relative to the data directory")
		}
		cleanDir = filepath.ToSlash(filepath.Clean(dir))
		if cleanDir == ".." || strings.HasPrefix(cleanDir, "../") {
			return "", fmt.Errorf("dir escapes the workspace")
		}
	}

	var entries []string
	addIfExists := func(rel string) {
		if cleanDir != "" && !strings.HasPrefix(rel, cleanDir+"/") && rel != cleanDir {
			return
		}
		abs := filepath.Join(root, filepath.FromSlash(rel))
		fi, err := os.Stat(abs)
		if err != nil || fi.IsDir() {
			return
		}
		entries = append(entries, fmt.Sprintf("%s (%d bytes)", rel, fi.Size()))
	}

	addIfExists("PERSONA.md")
	addIfExists("MEMORY.md")

	walkSub := func(sub string) {
		if cleanDir != "" && cleanDir != sub && !strings.HasPrefix(cleanDir, sub+"/") {
			return
		}
		target := filepath.Join(root, filepath.FromSlash(sub))
		if cleanDir != "" && strings.HasPrefix(cleanDir, sub+"/") {
			target = filepath.Join(root, filepath.FromSlash(cleanDir))
		}
		_ = filepath.WalkDir(target, func(p string, d os.DirEntry, err error) error {
			if err != nil {
				return nil
			}
			if d.IsDir() || strings.HasPrefix(d.Name(), ".") {
				return nil
			}
			rel, err := filepath.Rel(root, p)
			if err != nil {
				return nil
			}
			info, err := d.Info()
			if err != nil {
				return nil
			}
			entries = append(entries, fmt.Sprintf("%s (%d bytes)", filepath.ToSlash(rel), info.Size()))
			return nil
		})
	}

	walkSub("notes")
	walkSub("inbox")

	sort.Strings(entries)
	if len(entries) == 0 {
		return "(empty)", nil
	}
	return strings.Join(entries, "\n"), nil
}

func writeWorkspaceFile(root, rel, content string) (string, error) {
	abs, clean, err := resolveWritableWorkspacePath(root, rel)
	if err != nil {
		return "", err
	}
	if len(content) > workspaceWriteMaxBytes {
		return "", fmt.Errorf("%s would be too large", clean)
	}
	workspaceMu.Lock()
	defer workspaceMu.Unlock()
	if err := os.MkdirAll(filepath.Dir(abs), 0o755); err != nil {
		return "", err
	}
	if err := atomicWriteFile(abs, []byte(content), 0o600); err != nil {
		return "", err
	}
	return fmt.Sprintf("Wrote %s (%d bytes).", clean, len(content)), nil
}

func editWorkspaceFile(root, rel, oldText, newText string) (string, error) {
	abs, clean, err := resolveWritableWorkspacePath(root, rel)
	if err != nil {
		return "", err
	}
	if oldText == "" && newText == "" {
		return "", fmt.Errorf("old_text and new_text cannot both be empty")
	}
	workspaceMu.Lock()
	defer workspaceMu.Unlock()
	b, err := os.ReadFile(abs)
	if err != nil && !os.IsNotExist(err) {
		return "", err
	}
	cur := string(b)
	var next string
	if oldText == "" {
		next = cur + newText
	} else {
		n := strings.Count(cur, oldText)
		if n == 0 {
			return "", fmt.Errorf("old_text not found in %s", clean)
		}
		if n > 1 {
			return "", fmt.Errorf("old_text matched %d times in %s; include more context", n, clean)
		}
		next = strings.Replace(cur, oldText, newText, 1)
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

func registerWorkspaceTools(r *Registry, root string) error {
	if err := r.Register(Tool{
		Name:        "list_files",
		Description: "List files in the workspace (PERSONA.md, MEMORY.md, notes/*, inbox/*). Pass an optional dir such as \"notes\" or \"inbox\".",
		Parameters:  optionalProps(prop("dir", "string", "Optional subdirectory relative to the data directory")),
		Handler: func(ctx context.Context, args map[string]any) (string, error) {
			if err := ctx.Err(); err != nil {
				return "", err
			}
			return listWorkspaceFiles(root, stringArg(args, "dir"))
		},
	}); err != nil {
		return err
	}

	if err := r.Register(Tool{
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
			return writeWorkspaceFile(root, stringArg(args, "path"), stringArg(args, "content"))
		},
	}); err != nil {
		return err
	}

	return r.Register(Tool{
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
			return editWorkspaceFile(root, stringArg(args, "path"), stringArg(args, "old_text"), stringArg(args, "new_text"))
		},
	})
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
