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
type DataLayout struct {
	Root           string
	State          string
	AlwaysMD       string
	MemoriesRoot   string
	MemoriesDaily  string
	MemoriesWeekly string
}

func DefaultDataLayout() DataLayout {
	root := envDataRoot()
	return DataLayout{
		Root:           root,
		State:          filepath.Join(root, "state.json"),
		AlwaysMD:       filepath.Join(root, "ALWAYS.md"),
		MemoriesRoot:   filepath.Join(root, "memories"),
		MemoriesDaily:  filepath.Join(root, "memories", "daily"),
		MemoriesWeekly: filepath.Join(root, "memories", "weekly"),
	}
}

func (d DataLayout) EnsureDirs() error {
	for _, dir := range []string{d.Root, d.MemoriesRoot, d.MemoriesDaily, d.MemoriesWeekly} {
		if err := os.MkdirAll(dir, 0755); err != nil {
			return err
		}
	}
	return nil
}
