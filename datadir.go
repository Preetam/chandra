package main

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"time"
)

const timezone = "America/Los_Angeles"

func loadTimezone() *time.Location {
	loc, err := time.LoadLocation(timezone)
	if err != nil {
		return time.Local
	}
	return loc
}

// envDataRoot returns the directory holding all bot state (default "data").
func envDataRoot() string {
	if d := os.Getenv("CHANDRA_DATA_DIR"); d != "" {
		return d
	}
	return "data"
}

// DataLayout holds resolved paths under the data root.
// Older memories/ or ALWAYS.md files may still be on disk; the process leaves them alone.
type DataLayout struct {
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
}

func DefaultDataLayout() DataLayout {
	root := envDataRoot()
	return DataLayout{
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
	}
}

func (d DataLayout) EnsureDirs() error {
	for _, dir := range []string{d.Root, d.Inbox, d.Notes} {
		if dir == "" {
			continue
		}
		if err := os.MkdirAll(dir, 0755); err != nil {
			return err
		}
	}
	return nil
}

func (d DataLayout) LoadState() (*State, error) {
	return loadState(d.State)
}

func (d DataLayout) SaveState(s *State) error {
	return saveState(d.State, s)
}

func loadState(path string) (*State, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return &State{Offset: 0, Threads: map[string]ChatThread{}}, nil
		}
		return nil, err
	}

	var s State
	if err := json.Unmarshal(data, &s); err != nil {
		return nil, err
	}
	if s.Threads == nil {
		s.Threads = map[string]ChatThread{}
	}
	return &s, nil
}

func saveState(path string, s *State) error {
	data, err := json.MarshalIndent(s, "", "  ")
	if err != nil {
		return err
	}
	return atomicWriteFile(path, data, 0o600)
}

func atomicWriteFile(path string, data []byte, perm os.FileMode) (err error) {
	dir := filepath.Dir(path)
	f, err := os.CreateTemp(dir, ".tmp-*")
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
	if err = f.Close(); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}
