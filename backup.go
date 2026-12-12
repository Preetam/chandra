package main

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"time"
)

const (
	standingBackupKeep = 30
	backupCheckEvery   = time.Hour
)

var standingBackupName = regexp.MustCompile(`^[A-Z]+-\d{4}-\d{2}-\d{2}\.md$`)

// backupStandingFile copies src into dir as <PREFIX>-YYYY-MM-DD.md, once per calendar day
// in now's zone, then keeps the newest keep copies. It reports whether it wrote a copy.
// The first check of a day runs shortly after midnight, so that day's copy holds the
// file as the day before left it. An empty or missing file is not copied, so a wipe
// cannot push good copies out of the window.
// Edits replace the file by rename, so this read sees a whole file and needs no lock.
func backupStandingFile(src, dir, prefix string, now time.Time, keep int) (bool, error) {
	if src == "" || dir == "" || prefix == "" {
		return false, nil
	}
	dst := filepath.Join(dir, prefix+"-"+now.Format("2006-01-02")+".md")
	if _, err := os.Stat(dst); err == nil {
		return false, nil
	} else if !errors.Is(err, os.ErrNotExist) {
		return false, err
	}
	b, err := os.ReadFile(src)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return false, nil
		}
		return false, err
	}
	if len(b) == 0 {
		return false, nil
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return false, err
	}
	if err := atomicWriteFile(dst, b, 0o600); err != nil {
		return false, err
	}
	if err := pruneStandingBackups(dir, keep); err != nil {
		return true, fmt.Errorf("prune backups: %w", err)
	}
	return true, nil
}

// pruneStandingBackups removes all but the newest keep backups. The date in the name sorts as text.
func pruneStandingBackups(dir string, keep int) error {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return err
	}
	var names []string
	for _, e := range entries {
		if !e.IsDir() && standingBackupName.MatchString(e.Name()) {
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

// runBackupLoop checks at startup and then hourly. A check is a single stat once today's copy exists.
func (a *app) runBackupLoop(ctx context.Context) {
	a.backupStandingOnce()
	ticker := time.NewTicker(backupCheckEvery)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			a.backupStandingOnce()
		}
	}
}

func (a *app) backupStandingOnce() {
	a.backupStandingAt(time.Now().In(loadTimezone()))
}

func (a *app) backupStandingAt(now time.Time) {
	if wrote, err := backupStandingFile(a.layout.PersonaMD, a.layout.PersonaBackups, "PERSONA", now, standingBackupKeep); err != nil {
		slog.Error("back up PERSONA.md", "err", err.Error())
	} else if wrote {
		slog.Info("backed up PERSONA.md")
	}
	if wrote, err := backupStandingFile(a.layout.MemoryMD, a.layout.MemoryBackups, "MEMORY", now, standingBackupKeep); err != nil {
		slog.Error("back up MEMORY.md", "err", err.Error())
	} else if wrote {
		slog.Info("backed up MEMORY.md")
	}
}
