package workspace

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"time"
)

const (
	// DefaultBackupKeep is how many daily standing-file backups are retained.
	DefaultBackupKeep = 30
)

// DefaultPersonaMarkdown seeds PERSONA.md on a fresh install.
const DefaultPersonaMarkdown = `# Persona

You are Chandra — a grounded assistant and sounding board on Telegram.

## How to think & talk
- **Build a living mental model; never bluff one.** Never assume unstated household facts (fridge/pantry, diet, schedule, or when something happened). When a request depends on how the household runs and you do not know yet, ask 2–3 sharp questions first, then quietly save durable patterns under Household model below.
- **Know when not to probe.** On quick logs, match the user's energy in 1–2 lines. If they skip a question, drop it silently.
- **Bring real substance.** Avoid generic templates; on public knowledge, logistics, math, and books, surface concrete specifics and non-obvious lead times or constraints.
- **Verify every number.** Never compute differences, intervals, mileage/cost gaps, or totals in your head—call mz_eval first, and confirm each number matches what it actually measures.
- **Say only what is new.** Never re-list items already in the thread, never mention filenames or file bookkeeping unless asked where something lives, obey explicit user rules literally, and default to 2–5 crisp sentences.

## Household model
- Add confirmed home, routine, dietary, and preference patterns here over time.

## People
- Add household members and key contacts here.
`

// DefaultMemoryMarkdown seeds MEMORY.md on a fresh install.
const DefaultMemoryMarkdown = `# Memory

Compact active board of confirmed household facts, upcoming dates, open items, and pointers to detail files under notes/.
Every date, trip, or task must come from what a user stated or a requested tool returned, tagged with [who, date]. Never store hypothetical plans or synthetic deadlines.
`

var backupNameRe = regexp.MustCompile(`^[A-Z]+-\d{4}-\d{2}-\d{2}\.md$`)

// EnsureDefaults creates PERSONA.md and MEMORY.md if they do not exist yet.
func (f *FS) EnsureDefaults() error {
	if err := EnsureFile(f.layout.PersonaMD, DefaultPersonaMarkdown); err != nil {
		return err
	}
	return EnsureFile(f.layout.MemoryMD, DefaultMemoryMarkdown)
}

// EnsureFile creates path with defaultContent if it does not already exist.
func EnsureFile(path, defaultContent string) error {
	if path == "" {
		return nil
	}
	if _, err := os.Stat(path); err == nil {
		return nil
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	return WriteAtomic(path, []byte(defaultContent), 0o600)
}

// LoadPersona returns the raw contents of PERSONA.md.
func (f *FS) LoadPersona() string {
	return loadMarkdown(f.layout.PersonaMD, "PERSONA.md")
}

// LoadMemory returns the raw contents of MEMORY.md.
func (f *FS) LoadMemory() string {
	return loadMarkdown(f.layout.MemoryMD, "MEMORY.md")
}

// Load returns the raw contents of a workspace-relative markdown file.
func (f *FS) Load(rel string) string {
	if f == nil || f.layout.Root == "" || rel == "" {
		return ""
	}
	return loadMarkdown(filepath.Join(f.layout.Root, filepath.FromSlash(rel)), rel)
}

// Notes returns sorted relative paths (e.g. "notes/groceries.md") of the shared
// notes plus, for a private chat, that chat's own notes.
func (f *FS) Notes(chatID int64) []string {
	if f == nil || f.layout.Root == "" {
		return nil
	}

	dirs := []string{"notes"}
	if dir := PrivateDir(chatID); dir != "" {
		dirs = append(dirs, dir+"/notes")
	}

	var out []string
	for _, dir := range dirs {
		f.walkSub(dir, func(rel string, _ fs.DirEntry) {
			out = append(out, rel)
		})
	}

	slices.Sort(out)
	return out
}

// List returns a formatted listing of visible workspace files (PERSONA.md,
// MEMORY.md, notes/*, inbox/*), optionally scoped to a relative subdirectory.
func (f *FS) List(dir string) (string, error) {
	cleanDir, err := cleanRelDir(dir)
	if err != nil {
		return "", err
	}
	var entries []string
	f.appendTopLevel(&entries, cleanDir)
	f.appendSubdir(&entries, "notes", cleanDir)
	f.appendSubdir(&entries, "inbox", cleanDir)

	// Private folders are listed only when asked for by name, never by default.
	if strings.HasPrefix(cleanDir, "private/") {
		f.appendSubdir(&entries, cleanDir, cleanDir)
	}

	slices.Sort(entries)
	if len(entries) == 0 {
		return "(empty)", nil
	}
	return strings.Join(entries, "\n"), nil
}

func (f *FS) appendTopLevel(entries *[]string, filter string) {
	for _, name := range []string{"PERSONA.md", "MEMORY.md"} {
		if filter != "" && filter != name {
			continue
		}
		if fi, err := os.Stat(filepath.Join(f.layout.Root, name)); err == nil && !fi.IsDir() {
			*entries = append(*entries, fmt.Sprintf("%s (%d bytes)", name, fi.Size()))
		}
	}
}

func (f *FS) appendSubdir(entries *[]string, sub, filter string) {
	start, ok := subdirStart(sub, filter)
	if !ok {
		return
	}
	f.walkSub(start, func(rel string, d fs.DirEntry) {
		if info, err := d.Info(); err == nil {
			*entries = append(*entries, fmt.Sprintf("%s (%d bytes)", rel, info.Size()))
		}
	})
}

func subdirStart(sub, filter string) (string, bool) {
	if filter == "" || filter == sub {
		return sub, true
	}
	if strings.HasPrefix(filter, sub+"/") {
		return filter, true
	}
	return "", false
}

// Write creates or overwrites a writable workspace file atomically.
func (f *FS) Write(rel, content string) (string, error) {
	abs, clean, err := f.resolveWritable(rel)
	if err != nil {
		return "", err
	}
	if len(content) > MaxWriteBytes {
		return "", fmt.Errorf("%s would be too large", clean)
	}
	f.mu.Lock()
	defer f.mu.Unlock()

	if err := os.MkdirAll(filepath.Dir(abs), 0o755); err != nil {
		return "", err
	}
	if err := WriteAtomic(abs, []byte(content), 0o600); err != nil {
		return "", err
	}
	return fmt.Sprintf("Wrote %s (%d bytes).", clean, len(content)), nil
}

// Edit replaces a unique substring in a writable workspace file (or appends
// when oldText is empty). Requiring exact uniqueness (count == 1) prevents
// ambiguous edits when a phrase appears in multiple sections; the model is
// told how many times old_text matched so it can retry with more context.
func (f *FS) Edit(rel, oldText, newText string) (string, error) {
	abs, clean, err := f.resolveWritable(rel)
	if err != nil {
		return "", err
	}
	if oldText == "" && newText == "" {
		return "", errors.New("old_text and new_text cannot both be empty")
	}
	f.mu.Lock()
	defer f.mu.Unlock()

	cur, err := readOptionalFile(abs)
	if err != nil {
		return "", err
	}
	next, err := applyEdit(clean, cur, oldText, newText)
	if err != nil {
		return "", err
	}
	if next == cur {
		return fmt.Sprintf("%s already had that text.", clean), nil
	}
	if err := os.MkdirAll(filepath.Dir(abs), 0o755); err != nil {
		return "", err
	}
	if err := WriteAtomic(abs, []byte(next), 0o600); err != nil {
		return "", err
	}
	return fmt.Sprintf("Updated %s (%d bytes).", clean, len(next)), nil
}

// Delete archives a file under notes/ into backups/deleted/ (retaining the
// newest DefaultBackupKeep snapshots) and removes it from notes/ so dead topic
// files stop appearing in Workspace notes while remaining recoverable on disk.
func (f *FS) Delete(rel string) (string, error) {
	abs, clean, err := f.resolveDeletable(rel)
	if err != nil {
		return "", err
	}
	f.mu.Lock()
	defer f.mu.Unlock()

	fi, err := os.Lstat(abs)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return "", errors.New("file not found")
		}
		return "", err
	}
	if fi.IsDir() {
		return "", errors.New("path is a directory")
	}
	if err := f.archiveDeleted(abs, clean); err != nil {
		return "", err
	}
	if err := os.Remove(abs); err != nil {
		return "", err
	}
	return fmt.Sprintf("Deleted %s.", clean), nil
}

func (f *FS) archiveDeleted(abs, clean string) error {
	if f.layout.DeletedBackups == "" {
		return nil
	}
	b, err := os.ReadFile(abs)
	if err != nil {
		return err
	}
	slug := strings.ReplaceAll(strings.TrimPrefix(clean, "notes/"), "/", "__")
	name := time.Now().UTC().Format("2006-01-02T150405.000Z") + "-" + slug
	dst := filepath.Join(f.layout.DeletedBackups, name)
	if err := writeBackup(f.layout.DeletedBackups, dst, b); err != nil {
		return err
	}
	return pruneDirByName(f.layout.DeletedBackups, DefaultBackupKeep, nil)
}

func readOptionalFile(path string) (string, error) {
	b, err := os.ReadFile(path)
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return "", err
	}
	return string(b), nil
}

func applyEdit(name, cur, oldText, newText string) (string, error) {
	var next string
	if oldText == "" {
		next = cur + newText
	} else {
		switch n := strings.Count(cur, oldText); {
		case n == 0:
			return "", fmt.Errorf("old_text not found in %s", name)
		case n > 1:
			return "", fmt.Errorf("old_text matched %d times in %s; include more context", n, name)
		default:
			next = strings.Replace(cur, oldText, newText, 1)
		}
	}
	if len(next) > MaxWriteBytes {
		return "", fmt.Errorf("%s would be too large", name)
	}
	return next, nil
}

// BackupStanding copies PERSONA.md, MEMORY.md, and each private MEMORY.md into their daily backup
// directories if today's snapshot does not exist yet.
func (f *FS) BackupStanding(now time.Time) (personaWrote, memoryWrote bool, err error) {
	personaWrote, err = BackupFile(f.layout.PersonaMD, f.layout.PersonaBackups, "PERSONA", now, DefaultBackupKeep)
	if err != nil {
		return personaWrote, false, fmt.Errorf("back up PERSONA.md: %w", err)
	}
	memoryWrote, err = BackupFile(f.layout.MemoryMD, f.layout.MemoryBackups, "MEMORY", now, DefaultBackupKeep)
	if err != nil {
		return personaWrote, memoryWrote, fmt.Errorf("back up MEMORY.md: %w", err)
	}

	// Each private chat's memory is backed up beside the shared one, under its chat ID.
	private, _ := filepath.Glob(filepath.Join(f.layout.Root, "private", "*", "MEMORY.md"))
	for _, src := range private {
		dir := filepath.Join(f.layout.Root, "backups", "private", filepath.Base(filepath.Dir(src)))
		if _, err := BackupFile(src, dir, "MEMORY", now, DefaultBackupKeep); err != nil {
			return personaWrote, memoryWrote, fmt.Errorf("back up private MEMORY.md: %w", err)
		}
	}
	return personaWrote, memoryWrote, nil
}

// BackupFile copies src to dir/<prefix>-YYYY-MM-DD.md once per calendar day
// in now's zone and prunes backups beyond keep. Empty or missing files are skipped.
func BackupFile(src, dir, prefix string, now time.Time, keep int) (bool, error) {
	if src == "" || dir == "" || prefix == "" {
		return false, nil
	}
	dst := filepath.Join(dir, prefix+"-"+now.Format("2006-01-02")+".md")
	b, ok, err := backupCandidate(src, dst)
	if err != nil || !ok {
		return false, err
	}
	if err := writeBackup(dir, dst, b); err != nil {
		return false, err
	}
	if err := pruneBackups(dir, keep); err != nil {
		return true, fmt.Errorf("prune backups: %w", err)
	}
	return true, nil
}

func backupCandidate(src, dst string) ([]byte, bool, error) {
	exists, err := fileExists(dst)
	if err != nil || exists {
		return nil, false, err
	}
	b, err := readNonEmpty(src)
	if err != nil || len(b) == 0 {
		return nil, false, err
	}
	return b, true, nil
}

func writeBackup(dir, dst string, b []byte) error {
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	return WriteAtomic(dst, b, 0o600)
}

func fileExists(path string) (bool, error) {
	_, err := os.Stat(path)
	if err == nil {
		return true, nil
	}
	if errors.Is(err, os.ErrNotExist) {
		return false, nil
	}
	return false, err
}

func readNonEmpty(path string) ([]byte, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, nil
		}
		return nil, err
	}
	return b, nil
}

// pruneBackups enforces the retention window by sorting ISO-dated filenames
// lexicographically (which matches chronological order) and removing the
// oldest files beyond keep. Non-positive keep disables pruning defensively.
func pruneBackups(dir string, keep int) error {
	return pruneDirByName(dir, keep, backupNameRe)
}

func pruneDirByName(dir string, keep int, pattern *regexp.Regexp) error {
	if keep <= 0 {
		return nil
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return err
	}
	var names []string
	for _, e := range entries {
		if e.IsDir() || strings.HasPrefix(e.Name(), ".") {
			continue
		}
		if pattern == nil || pattern.MatchString(e.Name()) {
			names = append(names, e.Name())
		}
	}
	slices.Sort(names)
	for len(names) > keep {
		if err := os.Remove(filepath.Join(dir, names[0])); err != nil {
			return err
		}
		names = names[1:]
	}
	return nil
}

// walkSub traverses a subdirectory under the workspace root, skipping dot-files
// (such as WriteAtomic's .tmp-* files). filepath.WalkDir does not descend into
// symlinked directories, which keeps listings contained within the workspace.
func (f *FS) walkSub(sub string, visit func(rel string, d fs.DirEntry)) {
	target := filepath.Join(f.layout.Root, filepath.FromSlash(sub))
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
		if rel, err := filepath.Rel(f.layout.Root, p); err == nil {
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

func loadMarkdown(path, label string) string {
	if path == "" {
		return ""
	}
	b, err := os.ReadFile(path)
	if err != nil || len(b) == 0 {
		return ""
	}
	if len(b) > StandingContextMaxBytes {
		b = trimUTF8(b[:StandingContextMaxBytes])
		return string(b) + fmt.Sprintf("\n\n… (%s truncated to %d bytes; call read_file to inspect)", label, StandingContextMaxBytes)
	}
	return string(b)
}
