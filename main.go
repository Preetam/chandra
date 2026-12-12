// Command chandra runs a personal Telegram Chief of Staff assistant backed by
// OpenRouter and an unstructured, agent-maintained markdown workspace on disk.
package main

import (
	"context"
	"fmt"
	"log/slog"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/Preetam/chandra/internal/agent"
	"github.com/Preetam/chandra/internal/telegram"
	"github.com/Preetam/chandra/internal/workspace"
	"github.com/Preetam/chandra/openrouter"
)

func run() error {
	cfg, err := loadEnvConfig()
	if err != nil {
		return err
	}
	layout := workspace.DefaultLayout()
	ws := workspace.New(layout)
	if err := initWorkspace(layout, ws); err != nil {
		return err
	}
	state, err := loadState(layout.State)
	if err != nil {
		return fmt.Errorf("load state: %w", err)
	}

	reg := &agent.Registry{}
	if err := agent.RegisterBuiltinTools(reg, ws); err != nil {
		return fmt.Errorf("register tools: %w", err)
	}

	bot := &telegram.Bot{Token: cfg.BotToken}
	llm := &openrouter.Client{
		APIKey:     cfg.APIKey,
		AppTitle:   "Chandra",
		AppReferer: "https://github.com/Preetam/chandra",
	}

	ctx, cancel := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer cancel()

	a := newApp(appConfig{
		Bot:         bot,
		LLM:         llm,
		Model:       cfg.Model,
		Provider:    cfg.Provider,
		Layout:      layout,
		Workspace:   ws,
		Registry:    reg,
		Allowed:     cfg.Allowed,
		GroupID:     cfg.GroupID,
		PrimaryUser: cfg.PrimaryUser,
		State:       state,
		Root:        ctx,
	})
	go a.runScheduleLoop(ctx)
	go a.runBackupLoop(ctx)

	slog.Info("bot running")
	pollUpdates(ctx, bot, a)
	a.waitShutdown()
	fmt.Println("Stopped.")
	return nil
}

func initWorkspace(layout workspace.Layout, ws *workspace.FS) error {
	if err := layout.EnsureDirs(); err != nil {
		return fmt.Errorf("create data dirs: %w", err)
	}
	if err := ws.EnsureDefaults(); err != nil {
		return fmt.Errorf("ensure workspace defaults: %w", err)
	}
	if err := workspace.EnsureFile(layout.HeartbeatMD, agent.DefaultHeartbeatMarkdown); err != nil {
		return fmt.Errorf("ensure HEARTBEAT.md: %w", err)
	}
	return nil
}

func pollUpdates(ctx context.Context, bot *telegram.Bot, a *app) {
	for {
		updates, err := bot.GetUpdates(ctx, a.offset())
		if ctx.Err() != nil {
			return
		}
		if err != nil {
			slog.Error("get updates", "err", err.Error())
			select {
			case <-ctx.Done():
				return
			case <-time.After(2 * time.Second):
			}
			continue
		}
		for _, u := range updates {
			a.acceptUpdate(u)
		}
	}
}

func main() {
	slog.SetDefault(slog.New(slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{Level: slog.LevelInfo})))
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "%v\n", err)
		os.Exit(1)
	}
}
