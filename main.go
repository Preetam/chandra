// Command chandra runs a personal Telegram assistant backed by OpenRouter and
// an unstructured, agent-maintained markdown workspace on disk.
package main

import (
	"context"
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
	allowedRaw := os.Getenv("TELEGRAM_USER_ID")
	allowed, err := parseUserIDs(allowedRaw)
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
	workspace := NewWorkspace(layout.Root)
	registry := &Registry{}
	if err := registerBuiltinTools(registry, layout, workspace); err != nil {
		fmt.Fprintf(os.Stderr, "register tools: %v\n", err)
		os.Exit(1)
	}
	if err := layout.EnsureDirs(); err != nil {
		fmt.Fprintf(os.Stderr, "create data dirs: %v\n", err)
		os.Exit(1)
	}
	if err := workspace.EnsureDefaults(); err != nil {
		fmt.Fprintf(os.Stderr, "ensure workspace defaults: %v\n", err)
		os.Exit(1)
	}
	if err := ensureHeartbeatMarkdown(layout.HeartbeatMD); err != nil {
		fmt.Fprintf(os.Stderr, "ensure HEARTBEAT.md: %v\n", err)
		os.Exit(1)
	}

	state, err := layout.LoadState()
	if err != nil {
		fmt.Fprintf(os.Stderr, "load state: %v\n", err)
		os.Exit(1)
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	primaryUser := firstUserID(allowedRaw)
	a := newApp(appConfig{
		Bot:         bot,
		LLM:         llm,
		Model:       model,
		Layout:      layout,
		Workspace:   workspace,
		Registry:    registry,
		Allowed:     allowed,
		GroupID:     groupID,
		PrimaryUser: primaryUser,
		State:       state,
		Root:        ctx,
	})
	go a.runHeartbeatLoop(ctx)
	go a.runBackupLoop(ctx)

	sig := make(chan os.Signal, 1)
	signal.Notify(sig, syscall.SIGINT, syscall.SIGTERM)
	go func() {
		<-sig
		cancel()
	}()

	slog.Info("bot running")

loop:
	for {
		updates, err := bot.GetUpdates(ctx, a.offset())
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
