package main

import (
	"context"
	"log/slog"
	"net/url"
	"strings"
	"sync"
	"time"

	"github.com/Preetam/chandra/internal/agent"
	"github.com/Preetam/chandra/internal/telegram"
	"github.com/Preetam/chandra/openrouter"
)

// thinkingSender is the part of the Telegram API a thinkingDisplay needs.
type thinkingSender interface {
	SendDraft(chatID int64, draftID int, text string) error
	SendEphemeral(chatID, userID int64, text string) (int, error)
	EditEphemeral(chatID, userID int64, ephemeralID int, text string) error
	DeleteEphemeral(chatID, userID int64, ephemeralID int) error
}

var (
	_ thinkingSender           = (*telegram.Bot)(nil)
	_ agent.StreamingCompleter = (*openrouter.Client)(nil)
)

const (
	// thinkingRefresh spaces out updates: Telegram throttles edits, and
	// reasoning arrives in blocks rather than word by word.
	thinkingRefresh = 2 * time.Second
	// thinkingKeepAlive re-sends an unchanged draft before Telegram's 30-second
	// preview lapses, so a long web search does not blank the display.
	thinkingKeepAlive = 20 * time.Second
	// thinkingTail is how many characters of reasoning are shown. A turn's
	// reasoning runs to thousands; the end is the part that is current.
	thinkingTail = 300
	// thinkingDraftID names the turn's draft. Any non-zero value works because
	// a chat runs one turn at a time.
	thinkingDraftID = 1
)

// thinkingDisplay shows a turn's reasoning, while it is being generated, to the
// one person who asked: a draft in a private chat, an ephemeral message in a
// group. Reasoning is unfiltered and draws on notes other members may not have
// seen, so nobody else in a group gets it. The display never affects the turn:
// the first Telegram error turns it off.
type thinkingDisplay struct {
	send    thinkingSender
	chatID  int64
	userID  int64
	private bool

	// mu guards reasoning and source, which the model's stream reader writes.
	mu        sync.Mutex
	reasoning string
	source    string

	// The remaining fields are used only by the run goroutine.
	shown       string
	shownAt     time.Time
	ephemeralID int
	failed      bool
}

// Update records one stream event. It is the engine's Progress hook, so it only
// stores: Telegram is called from run, never from the model's read loop.
func (d *thinkingDisplay) Update(ev openrouter.StreamEvent) {
	d.mu.Lock()
	defer d.mu.Unlock()

	if ev.SourceURL != "" {
		d.source = ev.SourceURL
	}

	// Keep a bounded tail. Cutting mid-rune is harmless: the cut is further
	// back than text ever reaches.
	d.reasoning += ev.Reasoning
	if keep := 8 * thinkingTail; len(d.reasoning) > 2*keep {
		d.reasoning = d.reasoning[len(d.reasoning)-keep:]
	}
}

// run refreshes the display until ctx ends, then removes it.
func (d *thinkingDisplay) run(ctx context.Context) {
	ticker := time.NewTicker(thinkingRefresh)
	defer ticker.Stop()

	for ctx.Err() == nil {
		select {
		case <-ctx.Done():
		case now := <-ticker.C:
			d.refresh(now)
		}
	}

	d.remove()
}

func (d *thinkingDisplay) refresh(now time.Time) {
	text := d.text()
	if d.failed || text == "" {
		return
	}

	lapsing := d.private && now.Sub(d.shownAt) >= thinkingKeepAlive
	if text == d.shown && !lapsing {
		return
	}

	if err := d.show(text); err != nil {
		slog.Warn("thinking display off for this turn", "err", err.Error())
		d.failed = true

		return
	}

	d.shown = text
	d.shownAt = now
}

func (d *thinkingDisplay) show(text string) error {
	if d.private {
		return d.send.SendDraft(d.chatID, thinkingDraftID, text)
	}

	if d.ephemeralID != 0 {
		return d.send.EditEphemeral(d.chatID, d.userID, d.ephemeralID, text)
	}

	id, err := d.send.SendEphemeral(d.chatID, d.userID, text)
	d.ephemeralID = id

	return err
}

// remove deletes the group message. A draft needs nothing: Telegram drops it
// when the reply is sent.
func (d *thinkingDisplay) remove() {
	if d.ephemeralID == 0 {
		return
	}

	if err := d.send.DeleteEphemeral(d.chatID, d.userID, d.ephemeralID); err != nil {
		slog.Warn("delete thinking message", "err", err.Error())
	}
}

// text is what the display should show now: the end of the reasoning, and the
// page most recently returned by a web search.
func (d *thinkingDisplay) text() string {
	d.mu.Lock()
	reasoning, source := d.reasoning, d.source
	d.mu.Unlock()

	text := strings.Join(strings.Fields(reasoning), " ")
	if runes := []rune(text); len(runes) > thinkingTail {
		text = "…" + string(runes[len(runes)-thinkingTail:])
	}

	if u, err := url.Parse(source); err == nil && u.Hostname() != "" {
		text = strings.TrimSpace(text + "\nReading " + strings.TrimPrefix(u.Hostname(), "www."))
	}

	return text
}

// showThinking lets the person who sent msg watch this turn's reasoning, unless
// they turned that off with /thinking. The returned func ends the display and
// waits until it is removed, so it can never outlast the reply.
func (a *app) showThinking(ctx context.Context, msg *telegram.Message, engine *agent.Engine) func() {
	sender, ok := a.bot.(thinkingSender)
	if !ok || msg.From == nil || a.thinkingOff(msg.From.ID) {
		return func() {}
	}

	display := &thinkingDisplay{
		send:    sender,
		chatID:  msg.Chat.ID,
		userID:  msg.From.ID,
		private: msg.Chat.Type == "private",
	}
	engine.Progress = display.Update

	ctx, cancel := context.WithCancel(ctx)
	done := make(chan struct{})

	go func() {
		defer close(done)
		display.run(ctx)
	}()

	return func() {
		cancel()
		<-done
	}
}

func (a *app) thinkingOff(userID int64) bool {
	a.mu.Lock()
	defer a.mu.Unlock()

	return a.state.ThinkingOff[userID]
}

// toggleThinkingLocked flips whether userID sees live reasoning and returns the
// confirmation to send. It is on for everyone until they turn it off.
func (a *app) toggleThinkingLocked(userID int64) string {
	reply := "Live thinking is on. While I work, you see what I'm thinking and reading. Only you see it, and it disappears when I answer."

	if a.state.ThinkingOff[userID] {
		delete(a.state.ThinkingOff, userID)
	} else {
		if a.state.ThinkingOff == nil {
			a.state.ThinkingOff = map[int64]bool{}
		}

		a.state.ThinkingOff[userID] = true
		reply = "Live thinking is off. Send /thinking to turn it back on."
	}

	if err := a.saveStateLocked(); err != nil {
		slog.Error("save state", "err", err.Error())
	}

	return reply
}
