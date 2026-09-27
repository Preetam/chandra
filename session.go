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

const helpText = `Send a message or a file. I can answer, use tools, and send files back.

/cancel stops the current task
/reset clears this conversation
/confirm runs an action that asked for confirmation`

var dataMu sync.Mutex

type chatRun struct {
	cancel context.CancelFunc
	gen    int
}

// app is one process: Telegram updates in, one active turn per chat, state on disk.
type app struct {
	bot      messenger
	llm      completer
	model    string
	layout   DataLayout
	registry *Registry
	allowed  map[int64]struct{}
	groupID  int64
	state    *State
	root     context.Context

	runs   map[string]*chatRun
	queues map[string][]Update
	gen    map[string]int
	wg     sync.WaitGroup
}

func parseUserID(s string) (int64, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return 0, fmt.Errorf("set it to your numeric Telegram user id")
	}
	id, err := strconv.ParseInt(s, 10, 64)
	if err != nil || id <= 0 {
		return 0, fmt.Errorf("must be a positive integer")
	}
	return id, nil
}

// parseUserIDs reads a comma-separated allowlist. A single id still works.
func parseUserIDs(s string) (map[int64]struct{}, error) {
	parts := strings.Split(s, ",")
	out := make(map[int64]struct{}, len(parts))
	for _, part := range parts {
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
		return nil, fmt.Errorf("set it to your numeric Telegram user id")
	}
	return out, nil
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
		return 0, fmt.Errorf("must be the negative group chat id")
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
	dataMu.Lock()
	if u.UpdateID < a.state.Offset {
		dataMu.Unlock()
		return
	}
	prev := a.state.Offset
	a.state.Offset = u.UpdateID + 1
	if err := saveState(a.layout.State, a.state); err != nil {
		a.state.Offset = prev
		dataMu.Unlock()
		slog.Error("save state", "err", err.Error())
		return
	}

	msg := u.Message
	if msg == nil {
		dataMu.Unlock()
		return
	}
	if !a.allowedMessage(msg) {
		chatID := msg.Chat.ID
		userID := int64(0)
		if msg.From != nil {
			userID = msg.From.ID
		}
		dataMu.Unlock()
		slog.Info("rejected update", "user_id", userID, "chat_id", chatID, "chat_type", msg.Chat.Type)
		_ = a.bot.SendMessage(chatID, "This bot is private.")
		return
	}
	if strings.TrimSpace(messageText(msg)) == "" && !hasAttachment(msg) {
		dataMu.Unlock()
		return
	}

	chatKey := strconv.FormatInt(msg.Chat.ID, 10)
	switch commandOf(messageText(msg)) {
	case "cancel":
		a.cancelChatLocked(chatKey, msg.Chat.ID)
		return
	case "reset":
		a.resetChatLocked(chatKey)
		dataMu.Unlock()
		_ = a.bot.SendMessage(msg.Chat.ID, "Conversation cleared.")
		return
	}

	if _, busy := a.runs[chatKey]; busy {
		q := a.queues[chatKey]
		if len(q) >= maxQueuedPerChat {
			dataMu.Unlock()
			_ = a.bot.SendMessage(msg.Chat.ID, "Still working on an earlier message, and the queue is full. Send /cancel to stop it.")
			return
		}
		a.queues[chatKey] = append(q, u)
		dataMu.Unlock()
		return
	}
	a.launchLocked(chatKey, u)
	dataMu.Unlock()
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

func (a *app) cancelChatLocked(chatKey string, chatID int64) {
	_, busy := a.runs[chatKey]
	if busy {
		a.runs[chatKey].cancel()
	}
	delete(a.queues, chatKey)
	hadPending := false
	if a.state.Threads != nil {
		thread := a.state.Threads[chatKey]
		if thread.Pending != nil {
			thread.Pending = nil
			a.state.Threads[chatKey] = thread
			hadPending = true
			_ = saveState(a.layout.State, a.state)
		}
	}
	dataMu.Unlock()
	if busy {
		return
	}
	if hadPending {
		_ = a.bot.SendMessage(chatID, "Cancelled.")
		return
	}
	_ = a.bot.SendMessage(chatID, "Nothing is running.")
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
	_ = saveState(a.layout.State, a.state)
}

func (a *app) launchLocked(chatKey string, u Update) {
	ctx, cancel := context.WithCancel(a.root)
	gen := a.gen[chatKey]
	a.runs[chatKey] = &chatRun{cancel: cancel, gen: gen}
	a.wg.Add(1)
	go func() {
		defer a.wg.Done()
		defer cancel()
		a.runTurn(ctx, chatKey, gen, u)

		dataMu.Lock()
		defer dataMu.Unlock()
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
		default:
			slog.Error("save attachment", "err", err.Error())
			_ = a.bot.SendMessage(chatID, "I couldn't save that file.")
		}
		return
	}
	if (strings.TrimSpace(text) == "" && saved.Rel == "") || !a.stillCurrent(chatKey, gen) {
		return
	}

	dataMu.Lock()
	if a.gen[chatKey] != gen {
		dataMu.Unlock()
		return
	}
	thread := a.state.getOrInitThread(chatKey)
	thread.Pending = nil
	thread.Msgs = append(thread.Msgs, userMessage(u.Message, text, saved))
	if len(thread.Msgs) > maxTranscriptMsgs {
		thread.Msgs = thread.Msgs[len(thread.Msgs)-maxTranscriptMsgs:]
	}
	a.state.Threads[chatKey] = thread
	if err := saveState(a.layout.State, a.state); err != nil {
		dataMu.Unlock()
		slog.Error("save state", "err", err.Error())
		_ = a.bot.SendMessage(chatID, formatTelegramError(err))
		return
	}
	snapshot := thread
	dataMu.Unlock()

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
	turnMsgs, reply, pending, err := chatWithTools(turnCtx, a.llm, a.model, snapshot, env, a.registry, loadAlways(a.layout.AlwaysMD), a.layout.Root)
	// A turn that did not finish must not leave a confirmable action behind.
	if err != nil || ctx.Err() != nil {
		pending = nil
	}

	dataMu.Lock()
	if a.gen[chatKey] != gen {
		dataMu.Unlock()
		return
	}
	snapshot.Msgs = append(snapshot.Msgs, turnMsgs...)
	snapshot.Pending = pending
	a.state.Threads[chatKey] = snapshot
	saveErr := saveState(a.layout.State, a.state)
	dataMu.Unlock()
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
	dataMu.Lock()
	if a.gen[chatKey] != gen {
		dataMu.Unlock()
		return
	}
	thread := a.state.getOrInitThread(chatKey)
	pending := thread.Pending
	thread.Pending = nil
	thread.Msgs = append(thread.Msgs, userMessage(u.Message, strings.TrimSpace(messageText(u.Message)), savedFile{}))
	a.state.Threads[chatKey] = thread
	if err := saveState(a.layout.State, a.state); err != nil {
		thread.Pending = pending
		a.state.Threads[chatKey] = thread
		dataMu.Unlock()
		slog.Error("save state", "err", err.Error())
		_ = a.bot.SendMessage(chatID, formatTelegramError(err))
		return
	}
	dataMu.Unlock()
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
		if errors.Is(err, context.Canceled) {
			out = "Cancelled."
		} else if errors.Is(err, context.DeadlineExceeded) {
			out = "Error: timed out"
		} else {
			out = "Error: " + clipToolErr(err)
		}
	}
	out = truncateToolResultForPersist(out)

	dataMu.Lock()
	if a.gen[chatKey] != gen {
		dataMu.Unlock()
		return
	}
	thread = a.state.getOrInitThread(chatKey)
	thread.Msgs = append(thread.Msgs, Msg{Role: "assistant", Content: out})
	thread.Pending = nil
	a.state.Threads[chatKey] = thread
	_ = saveState(a.layout.State, a.state)
	dataMu.Unlock()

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
	if strings.TrimSpace(text) != "" {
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
		Time:       time.Unix(m.Date, 0).UTC().Format(time.RFC3339),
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

func trimQuote(s string, max int) string {
	s = strings.TrimSpace(s)
	r := []rune(s)
	if max <= 0 || len(r) <= max {
		return s
	}
	return strings.TrimSpace(string(r[:max])) + "…"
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
)

// userText saves an attachment under inbox/. The text is the caption only.
func (a *app) userText(ctx context.Context, msg *Message) (text string, saved savedFile, err error) {
	text = strings.TrimSpace(messageText(msg))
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

func (a *app) stillCurrent(chatKey string, gen int) bool {
	dataMu.Lock()
	defer dataMu.Unlock()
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
	dataMu.Lock()
	defer dataMu.Unlock()
	if err := saveState(a.layout.State, a.state); err != nil {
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
