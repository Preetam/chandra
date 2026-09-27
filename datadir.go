package main

import (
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
// Older memories/ files may still be on disk; the process leaves them alone.
type DataLayout struct {
	Root     string
	State    string
	Inbox    string
	AlwaysMD string
}

func DefaultDataLayout() DataLayout {
	root := envDataRoot()
	return DataLayout{
		Root:     root,
		State:    filepath.Join(root, "state.json"),
		Inbox:    filepath.Join(root, "inbox"),
		AlwaysMD: filepath.Join(root, "ALWAYS.md"),
	}
}

func (d DataLayout) EnsureDirs() error {
	for _, dir := range []string{d.Root, d.Inbox} {
		if err := os.MkdirAll(dir, 0755); err != nil {
			return err
		}
	}
	return nil
}

func atomicWriteFile(path string, data []byte, perm os.FileMode) error {
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, data, perm); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}
