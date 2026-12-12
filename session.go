package main

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	maxQueuedPerChat = 4
	shutdownWait     = 8 * time.Second
)

const helpText = `Send a message, a photo, or a voice note. I can answer, use tools, and send files back.

/cancel stops the current task
/reset clears this conversation
/confirm runs an action that asked for confirmation
/heartbeat runs a heartbeat check on demand
/memory runs a deep memory update now`

type chatRun struct {
	cancel    context.CancelFunc
	gen       int
	heartbeat bool
}

// appConfig groups the dependencies required to construct an app.
type appConfig struct {
	Bot         messenger
	LLM         completer
	Model       string
	Layout      DataLayout
	Workspace   WorkspaceStore
	Registry    *Registry
	Allowed     map[int64]struct{}
	GroupID     int64
	PrimaryUser int64
	State       *State
	Root        context.Context
}

// app coordinates Telegram updates, per-chat turn serialization, scheduled
// check-ins, and state persistence for one bot process.
type app struct {
	mu             sync.Mutex
	bot            messenger
	llm            completer
	model          string
	layout         DataLayout
	workspace      WorkspaceStore
	registry       *Registry
	allowed        map[int64]struct{}
	groupID        int64
	primaryChatID  int64
	state          *State
	root           context.Context
	engine         *TurnEngine
	speech         transcriber
	tidyRunning    bool
	lastReminderAt time.Time

	runs   map[string]*chatRun
	queues map[string][]Update
	gen    map[string]int
	wg     sync.WaitGroup
}

func newApp(cfg appConfig) *app {
	ws := cfg.Workspace
	if ws == nil {
		ws = NewWorkspace(cfg.Layout.Root)
	}
	primaryChat := cfg.GroupID
	if primaryChat == 0 {
		primaryChat = cfg.PrimaryUser
	}
	if primaryChat == 0 && len(cfg.Allowed) == 1 {
		for id := range cfg.Allowed {
			primaryChat = id
		}
	}
	a := &app{
		bot:           cfg.Bot,
		llm:           cfg.LLM,
		model:         cfg.Model,
		layout:        cfg.Layout,
		workspace:     ws,
		registry:      cfg.Registry,
		allowed:       cfg.Allowed,
		groupID:       cfg.GroupID,
		primaryChatID: primaryChat,
		state:         cfg.State,
		root:          cfg.Root,
		runs:          map[string]*chatRun{},
		queues:        map[string][]Update{},
		gen:           map[string]int{},
		engine: &TurnEngine{
			Client:    cfg.LLM,
			Model:     cfg.Model,
			Registry:  cfg.Registry,
			ImageRoot: cfg.Layout.Root,
			Workspace: ws,
		},
	}
	if t, ok := cfg.LLM.(transcriber); ok {
		a.speech = t
	}
	return a
}

func (a *app) offset() int64 {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.state.Offset
}

func (a *app) busyCount() int {
	a.mu.Lock()
	defer a.mu.Unlock()
	return len(a.runs)
}

func parseUserID(s string) (int64, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return 0, errors.New("set it to your numeric Telegram user id")
	}
	id, err := strconv.ParseInt(s, 10, 64)
	if err != nil || id <= 0 {
		return 0, errors.New("must be a positive integer")
	}
	return id, nil
}

// parseUserIDs reads a comma-separated allowlist. A single id still works.
func parseUserIDs(s string) (map[int64]struct{}, error) {
	out := map[int64]struct{}{}
	for part := range strings.SplitSeq(s, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		id, err := parseUserID(part)
		if err != nil {
			return nil, err
		}
		out[id] = struct{}{}
	}
	if len(out) == 0 {
		return nil, errors.New("set it to your numeric Telegram user id")
	}
	return out, nil
}

func firstUserID(s string) int64 {
	for part := range strings.SplitSeq(s, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		if id, err := parseUserID(part); err == nil && id > 0 {
			return id
		}
	}
	return 0
}

// parseGroupID reads the shared group chat. Empty means private chats only.
// A Telegram group id is negative.
func parseGroupID(s string) (int64, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return 0, nil
	}
	id, err := strconv.ParseInt(s, 10, 64)
	if err != nil || id >= 0 {
		return 0, errors.New("must be the negative group chat id")
	}
	return id, nil
}

func commandOf(text string) string {
	text = strings.TrimSpace(text)
	if !strings.HasPrefix(text, "/") {
		return ""
	}
	fields := strings.Fields(text)
	if len(fields) == 0 {
		return ""
	}
	name := strings.TrimPrefix(fields[0], "/")
	if i := strings.IndexByte(name, '@'); i >= 0 {
		name = name[:i]
	}
	return strings.ToLower(name)
}

// acceptUpdate records the update id, then runs, queues, or rejects it.
// The offset is saved before any tool runs, so a retry of the same update
// does not repeat a side effect.
func (a *app) acceptUpdate(u Update) {
	chatID, reply := a.routeUpdate(u)
	if reply != "" {
		_ = a.bot.SendMessage(chatID, reply)
	}
}

func (a *app) routeUpdate(u Update) (replyChatID int64, reply string) {
	a.mu.Lock()
	defer a.mu.Unlock()

	if u.UpdateID < a.state.Offset {
		return 0, ""
	}
	prev := a.state.Offset
	a.state.Offset = u.UpdateID + 1
	if err := a.layout.SaveState(a.state); err != nil {
		a.state.Offset = prev
		slog.Error("save state", "err", err.Error())
		return 0, ""
	}

	msg := u.Message
	if msg == nil {
		return 0, ""
	}
	if !a.allowedMessage(msg) {
		var userID int64
		if msg.From != nil {
			userID = msg.From.ID
		}
		slog.Info("rejected update", "user_id", userID, "chat_id", msg.Chat.ID, "chat_type", msg.Chat.Type)
		return msg.Chat.ID, "This bot is private."
	}
	if strings.TrimSpace(messageText(msg)) == "" && !hasAttachment(msg) {
		return 0, ""
	}

	chatKey := strconv.FormatInt(msg.Chat.ID, 10)
	switch commandOf(messageText(msg)) {
	case "cancel":
		wasBusy, hadPending := a.cancelChatLocked(chatKey)
		if wasBusy {
			return 0, ""
		}
		if hadPending {
			return msg.Chat.ID, "Cancelled."
		}
		return msg.Chat.ID, "Nothing is running."
	case "reset":
		a.resetChatLocked(chatKey)
		return msg.Chat.ID, "Conversation cleared."
	case "memory":
		if a.startMemoryPassLocked(msg.Chat.ID, time.Now()) {
			return msg.Chat.ID, "Updating memory."
		}
		return msg.Chat.ID, "Memory update is already running."
	}

	if run, busy := a.runs[chatKey]; busy {
		// A live message always preempts a background scheduled heartbeat so
		// max-reasoning check-ins never delay an interactive reply.
		if run.heartbeat {
			run.cancel()
		}
		q := a.queues[chatKey]
		if len(q) >= maxQueuedPerChat {
			return msg.Chat.ID, "Still working on an earlier message, and the queue is full. Send /cancel to stop it."
		}
		a.queues[chatKey] = append(q, u)
		return 0, ""
	}
	a.launchLocked(chatKey, u)
	return 0, ""
}

func (a *app) allowedMessage(msg *Message) bool {
	if msg.From == nil {
		return false
	}
	if _, ok := a.allowed[msg.From.ID]; !ok {
		return false
	}
	switch msg.Chat.Type {
	case "private":
		return true
	case "group", "supergroup":
		return a.groupID != 0 && msg.Chat.ID == a.groupID
	default:
		return false
	}
}

func (a *app) cancelChatLocked(chatKey string) (wasBusy bool, hadPending bool) {
	if run, busy := a.runs[chatKey]; busy {
		run.cancel()
		wasBusy = true
	}
	delete(a.queues, chatKey)
	if a.state.Threads != nil {
		thread := a.state.Threads[chatKey]
		if thread.Pending != nil {
			thread.Pending = nil
			a.state.Threads[chatKey] = thread
			hadPending = true
			_ = a.layout.SaveState(a.state)
		}
	}
	return wasBusy, hadPending
}

func (a *app) resetChatLocked(chatKey string) {
	a.gen[chatKey]++
	if run, ok := a.runs[chatKey]; ok {
		run.cancel()
		delete(a.runs, chatKey)
	}
	delete(a.queues, chatKey)
	if a.state.Threads == nil {
		a.state.Threads = map[string]ChatThread{}
	}
	a.state.Threads[chatKey] = ChatThread{Msgs: []Msg{}}
	_ = a.layout.SaveState(a.state)
}

func (a *app) startRunLocked(chatKey string, preemptible bool, fn func(ctx context.Context, gen int)) {
	ctx, cancel := context.WithCancel(a.root)
	gen := a.gen[chatKey]
	a.runs[chatKey] = &chatRun{cancel: cancel, gen: gen, heartbeat: preemptible}
	a.wg.Add(1)
	go func() {
		defer a.wg.Done()
		defer cancel()
		fn(ctx, gen)

		a.mu.Lock()
		defer a.mu.Unlock()
		if cur, ok := a.runs[chatKey]; ok && cur.gen == gen {
			delete(a.runs, chatKey)
		}
		if a.gen[chatKey] != gen {
			return
		}
		q := a.queues[chatKey]
		if len(q) == 0 {
			delete(a.queues, chatKey)
			return
		}
		next := q[0]
		a.queues[chatKey] = q[1:]
		a.launchLocked(chatKey, next)
	}()
}

func (a *app) launchLocked(chatKey string, u Update) {
	a.startRunLocked(chatKey, false, func(ctx context.Context, gen int) {
		a.runTurn(ctx, chatKey, gen, u)
	})
}

func (a *app) runTurn(ctx context.Context, chatKey string, gen int, u Update) {
	chatID := u.Message.Chat.ID
	typingCtx, stopTyping := context.WithCancel(ctx)
	defer stopTyping()
	go runTypingLoop(typingCtx, a.bot, chatID)

	switch commandOf(messageText(u.Message)) {
	case "start", "help":
		if a.stillCurrent(chatKey, gen) {
			_ = a.bot.SendMessage(chatID, helpText)
		}
		return
	case "confirm":
		a.runConfirm(ctx, chatKey, gen, u)
		return
	case "heartbeat":
		a.runHeartbeat(ctx, chatKey, gen, u)
		return
	}

	text, saved, err := a.userText(ctx, u.Message)
	if err != nil {
		switch {
		case errors.Is(err, context.Canceled):
			_ = a.bot.SendMessage(chatID, "Cancelled.")
		case errors.Is(err, errImageTooLarge):
			_ = a.bot.SendMessage(chatID, "That image is too large. Send it as a photo instead of a file.")
		case errors.Is(err, errPhotoTooLarge):
			_ = a.bot.SendMessage(chatID, "That photo is too large for me to view.")
		case err.Error() == "file is too large":
			_ = a.bot.SendMessage(chatID, "That file is too large.")
		case errors.Is(err, errUnheard):
			_ = a.bot.SendMessage(chatID, "I couldn't hear that voice note.")
		default:
			slog.Error("save attachment", "err", err.Error())
			_ = a.bot.SendMessage(chatID, "I couldn't save that file.")
		}
		return
	}
	if (strings.TrimSpace(text) == "" && saved.Rel == "") || !a.stillCurrent(chatKey, gen) {
		return
	}

	a.mu.Lock()
	if a.gen[chatKey] != gen {
		a.mu.Unlock()
		return
	}
	thread := a.state.getOrInitThread(chatKey)
	thread.Pending = nil
	spoken := userMessage(u.Message, text, saved)
	if u.Message.Voice != nil {
		spoken.Voice = true
	}
	thread.Msgs = append(thread.Msgs, spoken)
	if len(thread.Msgs) > maxTranscriptMsgs {
		thread.Msgs = thread.Msgs[len(thread.Msgs)-maxTranscriptMsgs:]
	}
	a.state.Threads[chatKey] = thread
	if err := a.layout.SaveState(a.state); err != nil {
		a.mu.Unlock()
		slog.Error("save state", "err", err.Error())
		_ = a.bot.SendMessage(chatID, formatTelegramError(err))
		return
	}
	snapshot := thread
	a.mu.Unlock()

	turnCtx, turnCancel := context.WithTimeout(ctx, turnTimeout)
	defer turnCancel()
	if estimateTokens(snapshot) > toolCompressThreshold {
		if err := maybeCompressToolRounds(turnCtx, a.llm, a.model, &snapshot); err != nil {
			logModelErr(err)
		}
	}
	if estimateTokens(snapshot) > tokenThreshold {
		if err := maybeSummarize(turnCtx, a.llm, a.model, &snapshot); err != nil {
			logModelErr(err)
		}
	}

	env := InboundEnvelope{
		Timestamp: time.Unix(u.Message.Date, 0),
		ChatID:    chatID,
		MessageID: u.Message.MessageID,
		Sender:    senderLabel(u.Message),
		Channel:   "telegram",
	}
	sink := &FileSink{}
	turnCtx = WithFileSink(turnCtx, sink)
	turnMsgs, reply, pending, err := a.engine.RunTurn(turnCtx, snapshot, env, a.workspace.LoadPersona(), a.workspace.LoadMemory())
	// A turn that did not finish must not leave a confirmable action behind.
	if err != nil || ctx.Err() != nil {
		pending = nil
	}

	a.mu.Lock()
	if a.gen[chatKey] != gen {
		a.mu.Unlock()
		return
	}
	if err == nil && ctx.Err() == nil {
		snapshot.Msgs = append(snapshot.Msgs, turnMsgs...)
		if len(snapshot.Msgs) > maxTranscriptMsgs {
			snapshot.Msgs = snapshot.Msgs[len(snapshot.Msgs)-maxTranscriptMsgs:]
		}
	}
	snapshot.Pending = pending
	a.state.Threads[chatKey] = snapshot
	saveErr := a.layout.SaveState(a.state)
	a.mu.Unlock()
	if saveErr != nil {
		slog.Error("save state", "err", saveErr.Error())
	}
	if !a.stillCurrent(chatKey, gen) {
		return
	}

	switch {
	case errors.Is(err, context.Canceled):
		_ = a.bot.SendMessage(chatID, "Cancelled.")
	case errors.Is(err, context.DeadlineExceeded):
		_ = a.bot.SendMessage(chatID, "That took too long, so I stopped.")
	case err != nil:
		logModelErr(err)
		_ = a.bot.SendMessage(chatID, formatTelegramError(err))
	default:
		if saveErr != nil {
			_ = a.bot.SendMessage(chatID, "I have an answer, but I couldn't save the conversation.")
		}
		a.deliver(ctx, chatID, u.Message.MessageID, ensureTelegramReply(reply), sink.Files())
	}
}

func (a *app) runConfirm(ctx context.Context, chatKey string, gen int, u Update) {
	chatID := u.Message.Chat.ID
	a.mu.Lock()
	if a.gen[chatKey] != gen {
		a.mu.Unlock()
		return
	}
	thread := a.state.getOrInitThread(chatKey)
	pending := thread.Pending
	thread.Pending = nil
	thread.Msgs = append(thread.Msgs, userMessage(u.Message, strings.TrimSpace(messageText(u.Message)), savedFile{}))
	a.state.Threads[chatKey] = thread
	if err := a.layout.SaveState(a.state); err != nil {
		thread.Pending = pending
		a.state.Threads[chatKey] = thread
		a.mu.Unlock()
		slog.Error("save state", "err", err.Error())
		_ = a.bot.SendMessage(chatID, formatTelegramError(err))
		return
	}
	a.mu.Unlock()
	if pending == nil {
		if a.stillCurrent(chatKey, gen) {
			_ = a.bot.SendMessage(chatID, "Nothing is waiting for confirmation.")
		}
		return
	}

	sink := &FileSink{}
	callCtx, cancel := context.WithTimeout(ctx, toolExecTimeout+time.Second)
	defer cancel()
	callCtx = WithFileSink(callCtx, sink)
	out, err := a.registry.Call(callCtx, pending.Name, pending.Args)
	if err != nil {
		switch {
		case errors.Is(err, context.Canceled):
			out = "Cancelled."
		case errors.Is(err, context.DeadlineExceeded):
			out = "Error: timed out"
		default:
			out = "Error: " + clipToolErr(err)
		}
	}
	out = truncateToolResultForPersist(out)

	a.mu.Lock()
	if a.gen[chatKey] != gen {
		a.mu.Unlock()
		return
	}
	thread = a.state.getOrInitThread(chatKey)
	thread.Msgs = append(thread.Msgs, Msg{Role: "assistant", Content: out})
	thread.Pending = nil
	a.state.Threads[chatKey] = thread
	_ = a.layout.SaveState(a.state)
	a.mu.Unlock()

	if !a.stillCurrent(chatKey, gen) {
		return
	}
	if errors.Is(err, context.Canceled) {
		_ = a.bot.SendMessage(chatID, "Cancelled.")
		return
	}
	if err != nil {
		slog.Info("confirmed tool failed", "tool", pending.Name)
		_ = a.bot.SendMessage(chatID, "That action failed.")
		return
	}
	a.deliver(ctx, chatID, u.Message.MessageID, out, sink.Files())
}

func (a *app) deliver(ctx context.Context, chatID int64, replyTo int, text string, files []OutboundFile) {
	if !isNoResponse(text) {
		var err error
		if replyTo != 0 {
			err = a.bot.SendReply(chatID, text, replyTo)
		} else {
			err = a.bot.SendMessage(chatID, text)
		}
		if err != nil {
			slog.Error("send message", "err", err.Error())
		}
	}
	for _, f := range files {
		if ctx.Err() != nil {
			return
		}
		var err error
		if f.Kind == "photo" {
			_ = a.bot.SendChatAction(chatID, "upload_photo")
			err = a.bot.SendPhoto(chatID, f.Path)
		} else {
			_ = a.bot.SendChatAction(chatID, "upload_document")
			err = a.bot.SendDocument(chatID, f.Path)
		}
		if err != nil {
			slog.Error("send file", "name", filepath.Base(f.Path), "err", err.Error())
			_ = a.bot.SendMessage(chatID, "I couldn't send "+filepath.Base(f.Path)+".")
		}
	}
}

type savedFile struct {
	Rel  string
	MIME string
	Name string
	Size int64
}

func userMessage(m *Message, text string, saved savedFile) Msg {
	msg := Msg{
		Role:       "user",
		Content:    text,
		Sender:     senderLabel(m),
		ChatID:     m.Chat.ID,
		MessageID:  m.MessageID,
		Time:       time.Unix(m.Date, 0).In(loadTimezone()).Format(time.RFC3339),
		AttachRel:  saved.Rel,
		AttachMIME: saved.MIME,
		AttachName: saved.Name,
		AttachSize: saved.Size,
	}
	if isViewableImageMIME(saved.MIME) {
		msg.ImageRel = saved.Rel
	}
	if m.From != nil {
		msg.SenderID = m.From.ID
	}
	if id, sender, quote, ok := replyTarget(m); ok {
		msg.ReplyToID = id
		msg.ReplyToSender = sender
		msg.ReplyToText = quote
	}
	return msg
}

const replyQuoteRunes = 200

func replyTarget(m *Message) (id int, sender, text string, ok bool) {
	if m == nil || m.ReplyToMessage == nil || m.ReplyToMessage.MessageID == 0 {
		return 0, "", "", false
	}
	parent := m.ReplyToMessage
	return parent.MessageID, senderLabel(parent), trimQuote(messageText(parent), replyQuoteRunes), true
}

func trimQuote(s string, limit int) string {
	s = strings.TrimSpace(s)
	r := []rune(s)
	if limit <= 0 || len(r) <= limit {
		return s
	}
	return strings.TrimSpace(string(r[:limit])) + "…"
}

func messageText(m *Message) string {
	if m == nil {
		return ""
	}
	if strings.TrimSpace(m.Text) != "" {
		return m.Text
	}
	return m.Caption
}

func hasAttachment(m *Message) bool {
	_, ok := attachmentOf(m)
	return ok
}

type inboundFile struct {
	FileID string
	Name   string
	Size   int64
	TooBig bool
}

func attachmentOf(m *Message) (inboundFile, bool) {
	if m == nil {
		return inboundFile{}, false
	}
	if m.Voice != nil && m.Voice.FileID != "" {
		return inboundFile{FileID: m.Voice.FileID, Name: "voice.ogg", Size: m.Voice.FileSize}, true
	}
	if m.Document != nil && m.Document.FileID != "" {
		name := m.Document.FileName
		if strings.TrimSpace(name) == "" {
			name = "file"
		}
		return inboundFile{FileID: m.Document.FileID, Name: name, Size: m.Document.FileSize}, true
	}
	if len(m.Photo) > 0 {
		p, ok := pickPhoto(m.Photo)
		if ok {
			return inboundFile{FileID: p.FileID, Name: "photo.jpg", Size: p.FileSize}, true
		}
		for _, p := range m.Photo {
			if p.FileID != "" {
				return inboundFile{TooBig: true}, true
			}
		}
	}
	return inboundFile{}, false
}

var (
	errImageTooLarge = errors.New("image is too large")
	errPhotoTooLarge = errors.New("photo is too large")
	errUnheard       = errors.New("voice note was not heard")
)

// transcriber turns a voice note into text. Language is detected by the model.
type transcriber interface {
	Transcribe(ctx context.Context, audio []byte, format string) (string, error)
}

// userText saves an attachment under inbox/. The text is the caption only,
// except a voice note, whose text is the transcript.
func (a *app) userText(ctx context.Context, msg *Message) (text string, saved savedFile, err error) {
	text = strings.TrimSpace(messageText(msg))
	if msg != nil && msg.Voice != nil && msg.Voice.FileID != "" {
		return a.voiceText(ctx, msg, text)
	}
	att, ok := attachmentOf(msg)
	if !ok {
		return text, savedFile{}, nil
	}
	if att.TooBig {
		return "", savedFile{}, errPhotoTooLarge
	}
	if att.Size > maxOutboundBytes {
		return "", savedFile{}, fmt.Errorf("file is too large")
	}
	if msg.Document != nil && documentLooksLikeImage(msg.Document) && att.Size > maxImageBytes {
		return "", savedFile{}, errImageTooLarge
	}
	if err = a.layout.EnsureDirs(); err != nil {
		return "", savedFile{}, err
	}
	name := inboundName(msg.MessageID, att.Name)
	dest := filepath.Join(a.layout.Inbox, name)
	limit := int64(maxOutboundBytes)
	if (msg.Document == nil && len(msg.Photo) > 0) || (msg.Document != nil && documentLooksLikeImage(msg.Document)) {
		limit = maxImageBytes
	}
	if err = a.bot.DownloadFile(ctx, att.FileID, dest, limit); err != nil {
		return "", savedFile{}, err
	}
	saved = savedFile{Rel: "inbox/" + name, Name: name}
	if fi, statErr := os.Stat(dest); statErr == nil {
		saved.Size = fi.Size()
	}
	if detected, mimeErr := visionMIME(dest); mimeErr == nil {
		saved.MIME = detected
		return text, saved, nil
	}
	if msg.Document != nil && documentLooksLikeImage(msg.Document) {
		if fi, statErr := os.Stat(dest); statErr == nil && fi.Size() > maxImageBytes {
			_ = os.Remove(dest)
			return "", savedFile{}, errImageTooLarge
		}
	}
	if msg.Document != nil && !strings.HasPrefix(strings.ToLower(msg.Document.MimeType), "image/") {
		saved.MIME = msg.Document.MimeType
	}
	return text, saved, nil
}

func (a *app) voiceText(ctx context.Context, msg *Message, caption string) (string, savedFile, error) {
	if a.speech == nil {
		return "", savedFile{}, errUnheard
	}
	att, ok := attachmentOf(msg)
	if !ok {
		return "", savedFile{}, errUnheard
	}
	if att.Size > maxOutboundBytes {
		return "", savedFile{}, fmt.Errorf("file is too large")
	}
	if err := a.layout.EnsureDirs(); err != nil {
		return "", savedFile{}, err
	}
	name := inboundName(msg.MessageID, att.Name)
	dest := filepath.Join(a.layout.Inbox, name)
	if err := a.bot.DownloadFile(ctx, att.FileID, dest, maxOutboundBytes); err != nil {
		return "", savedFile{}, err
	}
	defer func() { _ = os.Remove(dest) }()
	audio, err := os.ReadFile(dest)
	if err != nil {
		return "", savedFile{}, err
	}
	transcript, err := a.speech.Transcribe(ctx, audio, "ogg")
	if err != nil {
		slog.Error("transcribe voice", "err", err.Error())
		return "", savedFile{}, errUnheard
	}
	transcript = strings.TrimSpace(transcript)
	if transcript == "" {
		return "", savedFile{}, errUnheard
	}
	if caption == "" {
		return transcript, savedFile{}, nil
	}
	return caption + "\n" + transcript, savedFile{}, nil
}

func (a *app) stillCurrent(chatKey string, gen int) bool {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.gen[chatKey] == gen
}

func (a *app) waitShutdown() {
	done := make(chan struct{})
	go func() {
		a.wg.Wait()
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(shutdownWait):
		slog.Info("shutdown timed out waiting for the active turn")
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if err := a.layout.SaveState(a.state); err != nil {
		slog.Error("save state", "err", err.Error())
	}
}

func logModelErr(err error) {
	if err == nil {
		return
	}
	msg := err.Error()
	if i := strings.Index(msg, "metadata="); i >= 0 {
		msg = msg[:i] + "metadata=redacted"
	}
	slog.Error("model request failed", "err", clipForLog(msg))
}
