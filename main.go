package main

import (
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"os"
	"os/signal"
	"strconv"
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

	bot := &TelegramBot{Token: botToken}
	llm := &openrouter.Client{
		APIKey:     apiKey,
		AppTitle:   "Chandra",
		AppReferer: "https://github.com/Preetam/chandra",
	}

	layout := DefaultDataLayout()
	if err := layout.EnsureDirs(); err != nil {
		fmt.Fprintf(os.Stderr, "create data dirs: %v\n", err)
		os.Exit(1)
	}
	if err := ensureAlwaysMarkdown(layout); err != nil {
		fmt.Fprintf(os.Stderr, "ensure ALWAYS.md: %v\n", err)
		os.Exit(1)
	}

	state, err := loadState(layout.State)
	if err != nil {
		fmt.Fprintf(os.Stderr, "load state: %v\n", err)
		os.Exit(1)
	}

	quit := make(chan os.Signal, 1)
	signal.Notify(quit, syscall.SIGINT, syscall.SIGTERM)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go runHeartbeatLoop(ctx, state, layout)

	slog.Info("bot running")

	for {
		dataMu.Lock()
		offset := state.Offset
		dataMu.Unlock()

		updatesCh := make(chan []Update, 1)
		errCh := make(chan error, 1)
		go func(off int64) {
			u, err := bot.GetUpdates(off)
			if err != nil {
				errCh <- err
				return
			}
			updatesCh <- u
		}(offset)

		var updates []Update
		select {
		case <-quit:
			cancel()
			dataMu.Lock()
			if err := saveState(layout.State, state); err != nil {
				fmt.Fprintf(os.Stderr, "save state: %v\n", err)
			}
			dataMu.Unlock()
			fmt.Println("Stopped.")
			return
		case err := <-errCh:
			fmt.Fprintf(os.Stderr, "get updates: %v\n", err)
			continue
		case updates = <-updatesCh:
		}

		for _, u := range updates {
			handleUpdate(ctx, bot, state, layout, llm, model, u)
		}
	}
}

func handleUpdate(ctx context.Context, bot *TelegramBot, state *State, layout DataLayout, llm *openrouter.Client, model string, u Update) {
	if u.Message == nil || u.Message.Text == "" {
		dataMu.Lock()
		state.Offset = u.UpdateID + 1
		_ = saveState(layout.State, state)
		dataMu.Unlock()
		return
	}

	dataMu.Lock()
	defer dataMu.Unlock()

	typingCtx, cancelTyping := context.WithCancel(ctx)
	go runTypingLoop(typingCtx, bot, u.Message.Chat.ID)
	defer cancelTyping()

	chatID := strconv.FormatInt(u.Message.Chat.ID, 10)
	thread := state.getOrInitThread(chatID)
	thread.Msgs = append(thread.Msgs, Msg{Role: "user", Content: u.Message.Text})

	if len(thread.Msgs) > maxTranscriptMsgs {
		thread.Msgs = thread.Msgs[len(thread.Msgs)-maxTranscriptMsgs:]
	}
	if estimateTokens(thread) > toolCompressThreshold {
		if err := maybeCompressToolRounds(ctx, llm, model, &thread); err != nil {
			fmt.Fprintf(os.Stderr, "compress tool rounds: %v\n", err)
		}
		state.Threads[chatID] = thread
	}
	if estimateTokens(thread) > tokenThreshold {
		if err := maybeSummarize(ctx, llm, model, &thread); err != nil {
			fmt.Fprintf(os.Stderr, "summarize: %v\n", err)
		}
		state.Threads[chatID] = thread
	}

	env := InboundEnvelope{
		Timestamp: time.Unix(u.Message.Date, 0),
		ChatID:    u.Message.Chat.ID,
		MessageID: u.Message.MessageID,
		Sender:    senderLabel(u.Message),
		Channel:   "telegram",
	}

	turnMsgs, reply, err := chatWithTools(ctx, llm, model, thread, loadFullMemoryContext(layout), env, layout)
	if err != nil {
		fmt.Fprintf(os.Stderr, "%v\n", err)
		if sendErr := bot.SendMessage(u.Message.Chat.ID, formatTelegramError(err)); sendErr != nil {
			fmt.Fprintf(os.Stderr, "send error message: %v\n", sendErr)
		}
		state.Offset = u.UpdateID + 1
		_ = saveState(layout.State, state)
		return
	}

	thread.Msgs = append(thread.Msgs, turnMsgs...)
	state.Threads[chatID] = thread

	if err := bot.SendMessage(u.Message.Chat.ID, ensureTelegramReply(reply)); err != nil {
		fmt.Fprintf(os.Stderr, "send message: %v\n", err)
		if sendErr := bot.SendMessage(u.Message.Chat.ID, formatTelegramError(err)); sendErr != nil {
			fmt.Fprintf(os.Stderr, "send error message: %v\n", sendErr)
		}
	}

	state.Offset = u.UpdateID + 1
	if err := saveState(layout.State, state); err != nil {
		fmt.Fprintf(os.Stderr, "save state: %v\n", err)
		_ = bot.SendMessage(u.Message.Chat.ID, truncateTelegramText("Reply sent but failed to save state: "+err.Error(), telegramMaxMessageLen))
	}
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
