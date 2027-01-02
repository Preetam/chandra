// Package workspace manages all files under Chandra's data directory:
// path jailing, atomic writes, daily standing backups, unstructured markdown
// notes (PERSONA.md, MEMORY.md, notes/), media/file reading, and JSON state.
package workspace

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"unicode/utf8"
)

const (
	// MaxOutboundBytes is the largest file that can be saved to inbox or sent back.
	MaxOutboundBytes = 20 << 20
	// MaxImageBytes is the largest image sent to the vision model.
	MaxImageBytes = 5 << 20
	// MaxPDFBytes is the largest PDF attached to a tool result.
	MaxPDFBytes = 10 << 20
	// MaxReadTextBytes caps text returned by Read so tool outputs stay bounded.
	MaxReadTextBytes = 24_000
	// StandingContextMaxBytes caps PERSONA.md / MEMORY.md when loaded into context.
	StandingContextMaxBytes = 64_000
	// MaxWriteBytes caps any single markdown file written by the agent.
	MaxWriteBytes = 128_000
)

// Store is the narrow interface callers (such as the agent engine and tools)
// use to interact with the workspace. Tests can substitute a mock.
type Store interface {
	Root() string
	LoadPersona() string
	LoadMemory() string
	Load(rel string) string
	Notes(chatID int64) []string
	List(dir string) (string, error)
	Write(rel, content string) (string, error)
	Edit(rel, oldText, newText string) (string, error)
	Delete(rel string) (string, error)
	Read(rel string) (ReadResult, error)
	ResolveRead(rel string) (string, error)
	DataURL(rel string) (MediaURL, bool)
	StatSize(rel string) (int64, bool)
}

// Layout holds resolved paths under a Chandra data directory.
type Layout struct {
	Root           string
	State          string
	Inbox          string
	Notes          string
	PersonaMD      string
	MemoryMD       string
	HeartbeatMD    string
	RemindersMD    string
	PersonaBackups string
	MemoryBackups  string
	DeletedBackups string
}

// DefaultLayout resolves the data directory from CHANDRA_DATA_DIR (default "data").
func DefaultLayout() Layout {
	root := os.Getenv("CHANDRA_DATA_DIR")
	if root == "" {
		root = "data"
	}
	return NewLayout(root)
}

// NewLayout builds a Layout rooted at root.
func NewLayout(root string) Layout {
	root = filepath.Clean(root)
	return Layout{
		Root:           root,
		State:          filepath.Join(root, "state.json"),
		Inbox:          filepath.Join(root, "inbox"),
		Notes:          filepath.Join(root, "notes"),
		PersonaMD:      filepath.Join(root, "PERSONA.md"),
		MemoryMD:       filepath.Join(root, "MEMORY.md"),
		HeartbeatMD:    filepath.Join(root, "HEARTBEAT.md"),
		RemindersMD:    filepath.Join(root, "notes", "reminders.md"),
		PersonaBackups: filepath.Join(root, "backups", "persona"),
		MemoryBackups:  filepath.Join(root, "backups", "memory"),
		DeletedBackups: filepath.Join(root, "backups", "deleted"),
	}
}

// EnsureDirs creates the root, inbox, and notes directories if missing.
func (l Layout) EnsureDirs() error {
	for _, dir := range []string{l.Root, l.Inbox, l.Notes} {
		if dir == "" {
			continue
		}
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
	}
	return nil
}

// FS is the filesystem-backed Store rooted at a Layout.
//
// Concurrency: mu serializes read-modify-write mutations (Write and Edit) so
// concurrent turns cannot interleave an edit against a stale read. Pure reads
// are lock-free because every write finishes with WriteAtomic (write temp,
// fsync, rename), so readers observe either the complete old file or the
// complete new file — never a torn write.
type FS struct {
	layout Layout
	mu     sync.Mutex
}

// New creates a filesystem-backed Store rooted at layout.
func New(layout Layout) *FS {
	return &FS{layout: layout}
}

// Root returns the cleaned workspace root directory.
func (f *FS) Root() string {
	if f == nil {
		return ""
	}
	return f.layout.Root
}

// Layout returns the resolved Layout for this workspace.
func (f *FS) Layout() Layout {
	return f.layout
}

// ResolveRead validates that rel stays inside the workspace (following
// symlinks), is a regular file, and fits within MaxOutboundBytes.
func (f *FS) ResolveRead(rel string) (string, error) {
	abs, err := f.jailPath(rel)
	if err != nil {
		return "", err
	}
	abs, fi, err := f.statContained(abs)
	if err != nil {
		return "", err
	}
	if fi.IsDir() {
		return "", errors.New("path is a directory")
	}
	if fi.Size() > MaxOutboundBytes {
		return "", errors.New("file is too large")
	}
	return abs, nil
}

// StatSize returns the byte size of a workspace-relative file if it exists.
func (f *FS) StatSize(rel string) (int64, bool) {
	if f == nil || f.layout.Root == "" {
		return 0, false
	}
	abs, err := f.ResolveRead(rel)
	if err != nil {
		return 0, false
	}
	fi, err := os.Stat(abs)
	if err != nil {
		return 0, false
	}
	return fi.Size(), true
}

// resolveWritable restricts agent writes/edits to PERSONA.md, MEMORY.md, and
// files under notes/, protecting state.json, HEARTBEAT.md, backups/, and inbox/.
func (f *FS) resolveWritable(rel string) (abs, clean string, err error) {
	abs, err = f.jailPath(rel)
	if err != nil {
		return "", "", err
	}
	clean = filepath.ToSlash(filepath.Clean(strings.TrimSpace(rel)))
	if !isWritableWorkspacePath(clean) {
		return "", "", fmt.Errorf("can only write MEMORY.md, PERSONA.md, or files under notes/ (got %q)", rel)
	}
	if err := f.checkNoSymlinkEscape(abs); err != nil {
		return "", "", err
	}
	return abs, clean, nil
}

// resolvedRoot returns the cleaned, symlink-resolved workspace root so
// containment checks compare canonical paths on platforms where temporary or
// data paths sit behind symlinks (for example /var -> /private/var on macOS).
func (f *FS) resolvedRoot() string {
	root := filepath.Clean(f.layout.Root)
	if resolved, err := filepath.EvalSymlinks(root); err == nil {
		return filepath.Clean(resolved)
	}
	return root
}

// checkNoSymlinkEscape verifies that neither abs nor its deepest existing
// ancestor resolves outside the workspace root. Walking upward handles writes
// to nested paths whose leaf directories do not exist yet (e.g. notes/a/b.md),
// where calling EvalSymlinks directly on filepath.Dir(abs) would fail with
// ENOENT and mask a symlink higher up in the path.
func (f *FS) checkNoSymlinkEscape(abs string) error {
	root := f.resolvedRoot()
	if fi, err := os.Lstat(abs); err == nil && fi.Mode()&os.ModeSymlink != 0 {
		resolved, err := filepath.EvalSymlinks(abs)
		if err != nil || !pathWithin(root, filepath.Clean(resolved)) {
			return errors.New("path is outside the data directory")
		}
	}
	dir := filepath.Dir(abs)
	for {
		resolvedDir, err := filepath.EvalSymlinks(dir)
		if err == nil {
			if !pathWithin(root, filepath.Clean(resolvedDir)) {
				return errors.New("path is outside the data directory")
			}
			return nil
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return nil
		}
		dir = parent
	}
}

var privatePrefixRe = regexp.MustCompile(`^private/\d+/`)

// PrivateDir returns the folder that only chatID's own turns can open, or ""
// for a group chat (Telegram gives groups negative IDs), which has none.
func PrivateDir(chatID int64) string {
	if chatID <= 0 {
		return ""
	}

	return "private/" + strconv.FormatInt(chatID, 10)
}

// Access is what one turn may do with the workspace, decided by the chat it
// runs in. Every chat reads the shared files. A private chat also owns
// private/<its id>/, which no other chat can open.
type Access struct {
	ChatID int64
	// SharedReadOnly stops a private chat from changing shared files, so nothing
	// said privately can be written where the group reads it. It is set when a
	// group chat exists; a lone private chat owns the shared files too.
	SharedReadOnly bool
}

// CanRead reports whether the turn may open rel. state.json holds every chat's
// history and backups/ holds old copies of every file, so no turn can open them.
func (a Access) CanRead(rel string) bool {
	clean := filepath.ToSlash(filepath.Clean(strings.TrimSpace(rel)))
	if clean == "state.json" || clean == "backups" || strings.HasPrefix(clean, "backups/") {
		return false
	}

	if clean != "private" && !strings.HasPrefix(clean, "private/") {
		return true
	}

	own := PrivateDir(a.ChatID)

	return own != "" && (clean == own || strings.HasPrefix(clean, own+"/"))
}

// CanWrite reports whether the turn may change rel. PERSONA.md stays writable
// from a private chat because a preference about how Chandra works applies
// everywhere.
func (a Access) CanWrite(rel string) bool {
	if !a.CanRead(rel) {
		return false
	}

	own := PrivateDir(a.ChatID)
	if !a.SharedReadOnly || own == "" {
		return true
	}

	clean := filepath.ToSlash(filepath.Clean(strings.TrimSpace(rel)))

	return clean == "PERSONA.md" || strings.HasPrefix(clean, own+"/")
}

// A private folder mirrors the shared layout: its own MEMORY.md and notes/.
func isWritableWorkspacePath(clean string) bool {
	if clean == "PERSONA.md" {
		return true
	}

	return privatePrefixRe.ReplaceAllString(clean, "") == "MEMORY.md" || isNotesFilePath(clean)
}

func isNotesFilePath(clean string) bool {
	clean = privatePrefixRe.ReplaceAllString(clean, "")

	return strings.HasPrefix(clean, "notes/") && clean != "notes/"
}

// resolveDeletable restricts agent deletes strictly to files under notes/,
// protecting PERSONA.md, MEMORY.md, HEARTBEAT.md, state.json, inbox/, and backups/.
func (f *FS) resolveDeletable(rel string) (abs, clean string, err error) {
	abs, err = f.jailPath(rel)
	if err != nil {
		return "", "", err
	}
	clean = filepath.ToSlash(filepath.Clean(strings.TrimSpace(rel)))
	if !isNotesFilePath(clean) {
		return "", "", fmt.Errorf("can only delete files under notes/ (got %q)", rel)
	}
	if err := f.checkNoSymlinkEscape(abs); err != nil {
		return "", "", err
	}
	return abs, clean, nil
}

func (f *FS) jailPath(rel string) (string, error) {
	rel = strings.TrimSpace(rel)
	if rel == "" {
		return "", errors.New("path is required")
	}
	if filepath.IsAbs(rel) {
		return "", errors.New("path must be relative to the data directory")
	}
	root := filepath.Clean(f.layout.Root)
	abs := filepath.Clean(filepath.Join(root, rel))
	if !pathWithin(root, abs) {
		return "", errors.New("path is outside the data directory")
	}
	return abs, nil
}

// statContained verifies that abs exists and, if it is a symlink, resolves to
// a target inside the canonical workspace root before returning its FileInfo.
func (f *FS) statContained(abs string) (string, os.FileInfo, error) {
	fi, err := os.Lstat(abs)
	if err != nil {
		return "", nil, errors.New("file not found")
	}
	if fi.Mode()&os.ModeSymlink == 0 {
		return abs, fi, nil
	}
	resolved, err := filepath.EvalSymlinks(abs)
	if err != nil {
		return "", nil, errors.New("file not found")
	}
	resolved = filepath.Clean(resolved)
	if !pathWithin(f.resolvedRoot(), resolved) {
		return "", nil, errors.New("path is outside the data directory")
	}
	fi, err = os.Stat(resolved)
	if err != nil {
		return "", nil, errors.New("file not found")
	}
	return resolved, fi, nil
}

func pathWithin(root, target string) bool {
	rel, err := filepath.Rel(root, target)
	if err != nil {
		return false
	}
	return rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator))
}

// InboundName builds a safe filename under inbox/ prefixed with messageID.
func InboundName(messageID int, original string) string {
	base := filepath.Base(strings.TrimSpace(original))
	if base == "." || base == "" || base == string(filepath.Separator) {
		base = "file"
	}
	base = strings.Map(sanitizeFilenameRune, base)
	ext := filepath.Ext(base)
	if len(base) > 80 {
		keep := 80 - len(ext)
		if keep < 1 {
			base = "file"
		} else {
			for keep > 0 && !utf8.RuneStart(base[keep]) {
				keep--
			}
			base = base[:keep] + ext
		}
	}
	return fmt.Sprintf("%d-%s", messageID, base)
}

func sanitizeFilenameRune(r rune) rune {
	if r < 32 {
		return '_'
	}
	switch r {
	case '/', '\\', ':', '*', '?', '"', '<', '>', '|':
		return '_'
	default:
		return r
	}
}

// LoadJSON reads path into dst. Missing files return (false, nil).
func LoadJSON(path string, dst any) (bool, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return false, nil
		}
		return false, err
	}
	if err := json.Unmarshal(data, dst); err != nil {
		return false, err
	}
	return true, nil
}

// SaveJSON marshals v with indentation and writes it atomically at mode 0600.
func SaveJSON(path string, v any) error {
	data, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	return WriteAtomic(path, data, 0o600)
}

// WriteAtomic writes data to a temporary file in the target directory, fsyncs
// the file contents to disk, and atomically renames it over path. Placing the
// temp file in filepath.Dir(path) guarantees both paths sit on the same
// filesystem so rename(2) is atomic; calling Sync before Close prevents a
// crash right after rename from leaving a zero-byte file behind.
func WriteAtomic(path string, data []byte, perm os.FileMode) (err error) {
	f, err := os.CreateTemp(filepath.Dir(path), ".tmp-*")
	if err != nil {
		return err
	}
	tmp := f.Name()
	defer func() {
		if err != nil {
			_ = os.Remove(tmp)
		}
	}()

	if _, err = f.Write(data); err != nil {
		_ = f.Close()
		return err
	}
	if err = f.Chmod(perm); err != nil {
		_ = f.Close()
		return err
	}
	if err = f.Sync(); err != nil {
		_ = f.Close()
		return err
	}
	if err = f.Close(); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}
