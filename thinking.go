package main

import (
	"context"
	"html"
	"log/slog"
	"net/url"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/Preetam/chandra/internal/agent"
	"github.com/Preetam/chandra/internal/telegram"
	"github.com/Preetam/chandra/openrouter"
)

// thinkingSender is the part of the Telegram API a thinkingDisplay needs.
type thinkingSender interface {
	SendThinkingDraft(chatID int64, draftID int, html string) error
	SendEphemeral(chatID, userID int64, html string) (int, error)
	EditEphemeral(chatID, userID int64, ephemeralID int, html string) error
	DeleteEphemeral(chatID, userID int64, ephemeralID int) error
}

var (
	_ thinkingSender           = (*telegram.Bot)(nil)
	_ agent.StreamingCompleter = (*openrouter.Client)(nil)
)

const (
	// Reasoning streams word by word. Drafts are made for frequent updates; a
	// group allows a bot about 20 messages a minute, so it refreshes slower.
	thinkingDraftRefresh = time.Second
	thinkingGroupRefresh = 3 * time.Second
	// thinkingKeepAlive re-sends an unchanged draft before Telegram's 30-second
	// preview lapses, so a slow page fetch does not blank the display.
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

	// mu guards reasoning and step, which the model's stream reader writes.
	mu        sync.Mutex
	reasoning string
	step      string // the last search or page read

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

	if ev.SearchQuery != "" {
		d.step = "Searched “" + ev.SearchQuery + "”"
	}

	if u, err := url.Parse(ev.PageURL); err == nil && u.Hostname() != "" {
		d.step = "Read " + strings.TrimPrefix(u.Hostname(), "www.")
	}

	// Keep a bounded tail. Cutting mid-rune is harmless: the cut is further
	// back than the display ever reaches.
	d.reasoning += ev.Reasoning
	if keep := 8 * thinkingTail; len(d.reasoning) > 2*keep {
		d.reasoning = d.reasoning[len(d.reasoning)-keep:]
	}
}

// run shows the display at once, so the wait for the first thought is not
// silent, then refreshes it until ctx ends and removes it.
func (d *thinkingDisplay) run(ctx context.Context) {
	interval := thinkingGroupRefresh
	if d.private {
		interval = thinkingDraftRefresh
	}

	ticker := time.NewTicker(interval)
	defer ticker.Stop()

	d.refresh(time.Now())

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
	content := d.html()
	lapsing := d.private && now.Sub(d.shownAt) >= thinkingKeepAlive

	if d.failed || (content == d.shown && !lapsing) {
		return
	}

	if err := d.show(content); err != nil {
		slog.Warn("thinking display off for this turn", "err", err.Error())
		d.failed = true

		return
	}

	d.shown = content
	d.shownAt = now
}

func (d *thinkingDisplay) show(content string) error {
	if d.private {
		return d.send.SendThinkingDraft(d.chatID, thinkingDraftID, content)
	}

	if d.ephemeralID != 0 {
		return d.send.EditEphemeral(d.chatID, d.userID, d.ephemeralID, content)
	}

	id, err := d.send.SendEphemeral(d.chatID, d.userID, content)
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

// html is what the display should show now: a "Thinking…" label, the last
// search or page read, and the end of the reasoning in a quote. The label and
// quote are what tell it apart from a reply.
func (d *thinkingDisplay) html() string {
	d.mu.Lock()
	reasoning, step := d.reasoning, d.step
	d.mu.Unlock()

	label := "Thinking…"
	if step != "" {
		label = html.EscapeString(step) + "…"
	}

	// Only a draft may use Telegram's own thinking block.
	content := "<i>" + label + "</i>"
	if d.private {
		content = "<tg-thinking>" + label + "</tg-thinking>"
	}

	if notes := tailWords(reasoning, thinkingTail); notes != "" {
		content += "<blockquote>" + html.EscapeString(notes) + "</blockquote>"
	}

	return content
}

// tailWords returns the end of text on one line, at most limit characters long
// and starting at a whole word.
func tailWords(text string, limit int) string {
	words := strings.Fields(text)
	size := 0

	for i := len(words) - 1; i >= 0; i-- {
		size += utf8.RuneCountInString(words[i]) + 1
		if size > limit {
			return "…" + strings.Join(words[i+1:], " ")
		}
	}

	return strings.Join(words, " ")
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
