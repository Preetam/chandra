package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestWriteDailyMemoryFullReplace(t *testing.T) {
	dir := t.TempDir()
	layout := DataLayout{
		MemoriesDaily:  filepath.Join(dir, "daily"),
		MemoriesWeekly: filepath.Join(dir, "weekly"),
		MemoriesRoot:   filepath.Join(dir, "memories"),
	}
	_ = os.MkdirAll(layout.MemoriesDaily, 0755)
	msg := writeDailyMemoryFull(layout, "2026-03-22", "# day\n\nfixed")
	if !strings.Contains(msg, "replaced") {
		t.Fatal(msg)
	}
	b, err := os.ReadFile(filepath.Join(layout.MemoriesDaily, "2026-03-22.md"))
	if err != nil || string(b) != "# day\n\nfixed" {
		t.Fatalf("got %q err %v", string(b), err)
	}
}

func TestEnsureAlwaysMarkdownCreatesOnce(t *testing.T) {
	dir := t.TempDir()
	layout := DataLayout{AlwaysMD: filepath.Join(dir, "ALWAYS.md")}
	if err := ensureAlwaysMarkdown(layout); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(layout.AlwaysMD)
	if err != nil || len(b) == 0 {
		t.Fatalf("read %v err %v", len(b), err)
	}
	if err := ensureAlwaysMarkdown(layout); err != nil {
		t.Fatal(err)
	}
	b2, _ := os.ReadFile(layout.AlwaysMD)
	if string(b) != string(b2) {
		t.Fatal("file should be unchanged on second ensure")
	}
}

func TestLoadAlwaysContext(t *testing.T) {
	dir := t.TempDir()
	layout := DataLayout{AlwaysMD: filepath.Join(dir, "ALWAYS.md")}
	_ = os.WriteFile(layout.AlwaysMD, []byte("# hi\n"), 0644)
	s := loadAlwaysContext(layout)
	if !strings.Contains(s, "Standing instructions") || !strings.Contains(s, "# hi") {
		t.Fatalf("%q", s)
	}
}

func TestSearchMemoriesFindsLine(t *testing.T) {
	dir := t.TempDir()
	daily := filepath.Join(dir, "daily")
	weekly := filepath.Join(dir, "weekly")
	root := filepath.Join(dir, "memories")
	_ = os.MkdirAll(daily, 0755)
	_ = os.MkdirAll(weekly, 0755)
	_ = os.WriteFile(filepath.Join(daily, "2026-01-01.md"), []byte("alpha\nbeta gamma\n"), 0644)
	layout := DataLayout{
		MemoriesRoot:   root,
		MemoriesDaily:  daily,
		MemoriesWeekly: weekly,
	}
	out := searchMemories(layout, "beta")
	if !strings.Contains(out, "beta gamma") {
		t.Fatalf("got %q", out)
	}
}

func TestDefaultDataLayoutRespectsEnv(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("CHANDRA_DATA_DIR", dir)
	l := DefaultDataLayout()
	if l.Root != dir {
		t.Fatalf("root %q want %q", l.Root, dir)
	}
	if filepath.Base(l.AlwaysMD) != "ALWAYS.md" {
		t.Fatalf("always %s", l.AlwaysMD)
	}
}
