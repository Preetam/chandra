package main

import (
	"path/filepath"
	"testing"

	"github.com/Preetam/chandra/openrouter"
)

func TestLoadSaveStateRoundTrip(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "state.json")

	s := &State{
		Offset: 42,
		Threads: map[string]ChatThread{"abc": {Summary: "hi", Msgs: []Msg{
			{Role: "user", Content: "hello"},
			{Role: "assistant", Content: "", ToolCalls: []openrouter.ToolCall{toolCall("c1", "read_memory")}},
			{Role: "tool", ToolCallID: "c1", Content: "file"},
			{Role: "assistant", Content: "done"},
		}}},
	}
	if err := saveState(path, s); err != nil {
		t.Fatal(err)
	}

	s2, err := loadState(path)
	if err != nil {
		t.Fatal(err)
	}
	if s2.Offset != 42 {
		t.Fatalf("offset=%d", s2.Offset)
	}
	th, ok := s2.Threads["abc"]
	if !ok || th.Summary != "hi" || len(th.Msgs) != 4 {
		t.Fatalf("thread: %+v", th)
	}
	if th.Msgs[0].Content != "hello" || th.Msgs[1].Role != "assistant" || len(th.Msgs[1].ToolCalls) != 1 {
		t.Fatalf("msgs: %+v", th.Msgs)
	}
	if th.Msgs[0].ReplyToID != 0 || th.Msgs[0].ReplyToText != "" {
		t.Fatal("reply fields should stay empty")
	}
	if th.Msgs[2].ToolCallID != "c1" || th.Msgs[3].Content != "done" {
		t.Fatalf("tail: %+v", th.Msgs)
	}
}

func TestLoadStateMissing(t *testing.T) {
	s, err := loadState(filepath.Join(t.TempDir(), "nope.json"))
	if err != nil {
		t.Fatal(err)
	}
	if s.Offset != 0 || len(s.Threads) != 0 {
		t.Fatalf("expected empty state, got %+v", s)
	}
}
