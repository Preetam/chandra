package main

import (
	"errors"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/Preetam/chandra/internal/telegram"
	"github.com/Preetam/chandra/openrouter"
)

type mockThinkingSender struct {
	mock.Mock
}

func newMockThinkingSender(t *testing.T) *mockThinkingSender {
	t.Helper()

	m := &mockThinkingSender{}
	m.Test(t)
	t.Cleanup(func() { m.AssertExpectations(t) })

	return m
}

func (m *mockThinkingSender) SendThinkingDraft(chatID int64, draftID int, html string) error {
	return m.Called(chatID, draftID, html).Error(0)
}

func (m *mockThinkingSender) SendEphemeral(chatID, userID int64, html string) (int, error) {
	args := m.Called(chatID, userID, html)
	return args.Int(0), args.Error(1)
}

func (m *mockThinkingSender) EditEphemeral(chatID, userID int64, ephemeralID int, html string) error {
	return m.Called(chatID, userID, ephemeralID, html).Error(0)
}

func (m *mockThinkingSender) DeleteEphemeral(chatID, userID int64, ephemeralID int) error {
	return m.Called(chatID, userID, ephemeralID).Error(0)
}

// thinkingBot is a Telegram double that can also show thinking, like the real bot.
type thinkingBot struct {
	*mockBot
	*mockThinkingSender
}

// The mock fails on any call that is not expected, so each scenario also
// proves what the display does not send.
func TestThinkingDisplay(t *testing.T) {
	now := time.Date(2026, time.December, 26, 21, 0, 0, 0, time.UTC)

	t.Run("private chat shows a thinking draft at once and keeps it from lapsing", func(t *testing.T) {
		send := newMockThinkingSender(t)
		d := &thinkingDisplay{send: send, chatID: 7, userID: 7, private: true}

		send.On("SendThinkingDraft", int64(7), thinkingDraftID, "<tg-thinking>Thinking…</tg-thinking>").Return(nil).Once()
		d.refresh(now) // before the first thought

		content := "<tg-thinking>Thinking…</tg-thinking><blockquote>Is 3 &lt; 4? Checking the<br>list.</blockquote>"
		send.On("SendThinkingDraft", int64(7), thinkingDraftID, content).Return(nil).Twice()
		d.Update(openrouter.StreamEvent{Reasoning: "Is 3 < 4? Checking the\nlist."})

		later := now.Add(thinkingDraftRefresh)
		d.refresh(later)
		d.refresh(later.Add(thinkingDraftRefresh)) // unchanged, so nothing is sent
		d.refresh(later.Add(thinkingKeepAlive))    // unchanged, but the preview is about to lapse

		d.remove() // a draft disappears on its own
	})

	t.Run("group shows the asker one ephemeral message, edits it, then deletes it", func(t *testing.T) {
		send := newMockThinkingSender(t)
		d := &thinkingDisplay{send: send, chatID: -100, userID: 7}

		send.On("SendEphemeral", int64(-100), int64(7), "<i>Thinking…</i>").Return(42, nil).Once()
		d.refresh(now)

		first := "<i>Thinking…</i><blockquote>Prices first.<br>→ Searched “a &amp; b”</blockquote>"
		send.On("EditEphemeral", int64(-100), int64(7), 42, first).Return(nil).Once()
		d.Update(openrouter.StreamEvent{Reasoning: "Prices first.\n"})
		d.Update(openrouter.StreamEvent{SearchQuery: "a & b"})
		d.refresh(now.Add(thinkingGroupRefresh))

		// Later text is added below what is already on screen.
		second := strings.TrimSuffix(first, "</blockquote>") + "<br>→ Read example.com<br>Found it.</blockquote>"
		send.On("EditEphemeral", int64(-100), int64(7), 42, second).Return(nil).Once()
		d.Update(openrouter.StreamEvent{PageURL: "https://www.example.com/fares?from=a"})
		d.Update(openrouter.StreamEvent{Reasoning: "Found it."})
		d.refresh(now.Add(2 * thinkingGroupRefresh))
		d.refresh(now.Add(time.Minute)) // a group message does not lapse

		send.On("DeleteEphemeral", int64(-100), int64(7), 42).Return(nil).Once()
		d.remove()
	})

	t.Run("shows all of a long turn, up to Telegram's limit", func(t *testing.T) {
		d := &thinkingDisplay{private: true}
		d.Update(openrouter.StreamEvent{Reasoning: "First thought. "})
		d.Update(openrouter.StreamEvent{Reasoning: strings.Repeat("é", 20_000)})
		assert.Contains(t, d.html(), "<blockquote>First thought. é")

		d.Update(openrouter.StreamEvent{Reasoning: strings.Repeat("é", 20_000) + " the end"})
		assert.Contains(t, d.html(), "<blockquote>…é")
		assert.Contains(t, d.html(), "é the end</blockquote>")
		assert.Less(t, utf8.RuneCountInString(d.html()), 32_768)
	})

	t.Run("a Telegram error turns it off for the rest of the turn", func(t *testing.T) {
		send := newMockThinkingSender(t)
		d := &thinkingDisplay{send: send, chatID: -100, userID: 7}

		send.On("SendEphemeral", int64(-100), int64(7), mock.Anything).Return(0, errors.New("not an admin")).Once()
		d.refresh(now)

		d.Update(openrouter.StreamEvent{Reasoning: "One."})
		d.refresh(now.Add(thinkingGroupRefresh))
		d.remove()
	})
}

func TestThinkingSwitch(t *testing.T) {
	a, bot, layout := testApp(t, newMockLLM(t), 0)
	send := newMockThinkingSender(t)
	send.On("SendThinkingDraft", int64(7), thinkingDraftID, mock.Anything).Return(nil).Maybe()
	a.bot = &thinkingBot{mockBot: bot, mockThinkingSender: send}
	msg := &telegram.Message{Chat: telegram.Chat{ID: 7, Type: "private"}, From: &telegram.User{ID: 7}}

	watching := func() bool {
		engine := *a.engine
		stop := a.showThinking(t.Context(), msg, &engine)
		stop()

		return engine.Progress != nil
	}

	t.Run("is on until the sender turns it off", func(t *testing.T) {
		assert.True(t, watching())

		bot.On("SendMessage", int64(7), mock.Anything).Return(nil).Once()
		a.acceptUpdate(userMsgUpdate(1, 7, 7, "private", "/thinking"))
		assert.False(t, watching())
	})

	t.Run("the choice survives a restart", func(t *testing.T) {
		saved, err := loadState(layout.State)
		require.NoError(t, err)
		assert.True(t, saved.ThinkingOff[7])
	})

	t.Run("sending it again turns it back on", func(t *testing.T) {
		bot.On("SendMessage", int64(7), mock.Anything).Return(nil).Once()
		a.acceptUpdate(userMsgUpdate(2, 7, 7, "private", "/thinking"))
		assert.True(t, watching())
	})

	t.Run("is skipped when the bot cannot show it", func(t *testing.T) {
		a.bot = bot
		assert.False(t, watching())
	})
}
