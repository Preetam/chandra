package main

import (
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/Preetam/chandra/openrouter"
)

func main() {
	slog.SetDefault(slog.New(slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{
		Level: slog.LevelInfo,
	})))

	botToken := os.Getenv("TELEGRAM_BOT_TOKEN")
	apiKey := os.Getenv("OPENROUTER_API_KEY")
	if botToken == "" {
		fmt.Fprintf(os.Stderr, "TELEGRAM_BOT_TOKEN is required\n")
		os.Exit(1)
	}
	if apiKey == "" {
		fmt.Fprintf(os.Stderr, "OPENROUTER_API_KEY is required\n")
		os.Exit(1)
	}

	model := os.Getenv("OPENROUTER_MODEL")
	if model == "" {
		model = defaultOpenRouterModel
	}
	allowed, err := parseUserIDs(os.Getenv("TELEGRAM_USER_ID"))
	if err != nil {
		fmt.Fprintf(os.Stderr, "TELEGRAM_USER_ID: %v\n", err)
		os.Exit(1)
	}
	groupID, err := parseGroupID(os.Getenv("TELEGRAM_GROUP_ID"))
	if err != nil {
		fmt.Fprintf(os.Stderr, "TELEGRAM_GROUP_ID: %v\n", err)
		os.Exit(1)
	}

	bot := &TelegramBot{Token: botToken}
	llm := &openrouter.Client{
		APIKey:     apiKey,
		AppTitle:   "Chandra",
		AppReferer: "https://github.com/Preetam/chandra",
	}

	layout := DefaultDataLayout()
	registry := &Registry{}
	if err := registerBuiltinTools(registry, layout); err != nil {
		fmt.Fprintf(os.Stderr, "register tools: %v\n", err)
		os.Exit(1)
	}
	if err := layout.EnsureDirs(); err != nil {
		fmt.Fprintf(os.Stderr, "create data dirs: %v\n", err)
		os.Exit(1)
	}
	if err := ensureAlwaysMarkdown(layout.AlwaysMD); err != nil {
		fmt.Fprintf(os.Stderr, "ensure ALWAYS.md: %v\n", err)
		os.Exit(1)
	}

	state, err := loadState(layout.State)
	if err != nil {
		fmt.Fprintf(os.Stderr, "load state: %v\n", err)
		os.Exit(1)
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	a := &app{
		bot:      bot,
		llm:      llm,
		model:    model,
		layout:   layout,
		registry: registry,
		allowed:  allowed,
		groupID:  groupID,
		state:    state,
		root:     ctx,
		runs:     map[string]*chatRun{},
		queues:   map[string][]Update{},
		gen:      map[string]int{},
	}

	sig := make(chan os.Signal, 1)
	signal.Notify(sig, syscall.SIGINT, syscall.SIGTERM)
	go func() {
		<-sig
		cancel()
	}()

	slog.Info("bot running")

loop:
	for {
		dataMu.Lock()
		offset := state.Offset
		dataMu.Unlock()

		updates, err := bot.GetUpdates(ctx, offset)
		if ctx.Err() != nil {
			break
		}
		if err != nil {
			slog.Error("get updates", "err", err.Error())
			select {
			case <-ctx.Done():
				break loop
			case <-time.After(2 * time.Second):
			}
			continue
		}
		for _, u := range updates {
			a.acceptUpdate(u)
		}
	}
	a.waitShutdown()
	fmt.Println("Stopped.")
}

func loadState(path string) (*State, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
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
	return atomicWriteFile(path, data, 0600)
}
