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

func (m *mockThinkingSender) SendDraft(chatID int64, draftID int, text string) error {
	return m.Called(chatID, draftID, text).Error(0)
}

func (m *mockThinkingSender) SendEphemeral(chatID, userID int64, text string) (int, error) {
	args := m.Called(chatID, userID, text)
	return args.Int(0), args.Error(1)
}

func (m *mockThinkingSender) EditEphemeral(chatID, userID int64, ephemeralID int, text string) error {
	return m.Called(chatID, userID, ephemeralID, text).Error(0)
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

	t.Run("private chat shows a draft and keeps it from lapsing", func(t *testing.T) {
		send := newMockThinkingSender(t)
		d := &thinkingDisplay{send: send, chatID: 7, userID: 7, private: true}

		d.refresh(now) // nothing to show yet

		d.Update(openrouter.StreamEvent{Reasoning: "Checking the\nlist."})
		send.On("SendDraft", int64(7), thinkingDraftID, "Checking the list.").Return(nil).Twice()

		d.refresh(now)
		d.refresh(now.Add(thinkingRefresh))   // unchanged, so nothing is sent
		d.refresh(now.Add(thinkingKeepAlive)) // unchanged, but the preview is about to lapse

		d.remove() // a draft disappears on its own
	})

	t.Run("group shows the asker one ephemeral message, edits it, then deletes it", func(t *testing.T) {
		send := newMockThinkingSender(t)
		d := &thinkingDisplay{send: send, chatID: -100, userID: 7}

		send.On("SendEphemeral", int64(-100), int64(7), "Looking it up.").Return(42, nil).Once()
		d.Update(openrouter.StreamEvent{Reasoning: "Looking it up."})
		d.refresh(now)

		send.On("EditEphemeral", int64(-100), int64(7), 42, "Looking it up. Found it.\nReading example.com").Return(nil).Once()
		d.Update(openrouter.StreamEvent{SourceURL: "https://www.example.com/fares?from=a"})
		d.Update(openrouter.StreamEvent{Reasoning: " Found it."})
		d.refresh(now.Add(thinkingRefresh))
		d.refresh(now.Add(thinkingKeepAlive)) // a group message does not lapse

		send.On("DeleteEphemeral", int64(-100), int64(7), 42).Return(nil).Once()
		d.remove()
	})

	t.Run("shows only the end of long reasoning", func(t *testing.T) {
		send := newMockThinkingSender(t)
		d := &thinkingDisplay{send: send, chatID: 7, userID: 7, private: true}

		for range 100 {
			d.Update(openrouter.StreamEvent{Reasoning: strings.Repeat("é", 100) + " "})
		}
		d.Update(openrouter.StreamEvent{Reasoning: "the end"})

		text := d.text()
		assert.True(t, strings.HasPrefix(text, "…"))
		assert.True(t, strings.HasSuffix(text, "the end"))
		assert.Equal(t, thinkingTail+1, utf8.RuneCountInString(text))
		assert.True(t, utf8.ValidString(text))
		assert.Less(t, len(d.reasoning), 100*200, "the stored reasoning must stay bounded")
	})

	t.Run("a Telegram error turns it off for the rest of the turn", func(t *testing.T) {
		send := newMockThinkingSender(t)
		d := &thinkingDisplay{send: send, chatID: -100, userID: 7}

		send.On("SendEphemeral", int64(-100), int64(7), "One.").Return(0, errors.New("not supported")).Once()
		d.Update(openrouter.StreamEvent{Reasoning: "One."})
		d.refresh(now)

		d.Update(openrouter.StreamEvent{Reasoning: " Two."})
		d.refresh(now.Add(thinkingRefresh))
		d.remove()
	})
}

func TestThinkingSwitch(t *testing.T) {
	a, bot, layout := testApp(t, newMockLLM(t), 0)
	a.bot = &thinkingBot{mockBot: bot, mockThinkingSender: newMockThinkingSender(t)}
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
