package main

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/Preetam/chandra/internal/agent"
	"github.com/Preetam/chandra/internal/telegram"
	"github.com/Preetam/chandra/internal/workspace"
	"github.com/Preetam/chandra/openrouter"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"
)

type mockBot struct {
	mock.Mock
}

func newMockBot(t *testing.T) *mockBot {
	t.Helper()
	b := &mockBot{}
	b.Test(t)
	t.Cleanup(func() { b.AssertExpectations(t) })
	return b
}

func (b *mockBot) SendMessage(chatID int64, text string) error {
	return b.Called(chatID, text).Error(0)
}
func (b *mockBot) SendReply(chatID int64, text string, replyTo int) error {
	return b.Called(chatID, text, replyTo).Error(0)
}
func (b *mockBot) SendChatAction(chatID int64, action string) error {
	return b.Called(chatID, action).Error(0)
}
func (b *mockBot) SendPhoto(chatID int64, path string) error {
	return b.Called(chatID, path).Error(0)
}
func (b *mockBot) SendDocument(chatID int64, path string) error {
	return b.Called(chatID, path).Error(0)
}
func (b *mockBot) DownloadFile(ctx context.Context, fileID, dest string, maxBytes int64) error {
	return b.Called(ctx, fileID, dest, maxBytes).Error(0)
}

type mockLLM struct {
	mock.Mock
	mu   sync.Mutex
	reqs []openrouter.ChatCompletionRequest
}

func newMockLLM(t *testing.T) *mockLLM {
	t.Helper()
	m := &mockLLM{}
	m.Test(t)
	t.Cleanup(func() { m.AssertExpectations(t) })
	return m
}

func (m *mockLLM) ChatCompletion(ctx context.Context, req *openrouter.ChatCompletionRequest) (*openrouter.ChatCompletionResponse, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	m.mu.Lock()
	m.reqs = append(m.reqs, *req)
	m.mu.Unlock()
	args := m.Called(ctx, req)
	var resp *openrouter.ChatCompletionResponse
	if v := args.Get(0); v != nil {
		resp = v.(*openrouter.ChatCompletionResponse)
	}
	return resp, args.Error(1)
}

func (m *mockLLM) request(i int) openrouter.ChatCompletionRequest {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.reqs[i]
}

func (m *mockLLM) calls() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return len(m.reqs)
}

type hearingLLM struct {
	*mockLLM
	transcript string
	format     string
}

func (h *hearingLLM) Transcribe(_ context.Context, _ []byte, format string) (string, error) {
	h.format = format
	if h.transcript == "" {
		return "", errors.New("empty transcript")
	}
	return h.transcript, nil
}

func textResp(text string) *openrouter.ChatCompletionResponse {
	return &openrouter.ChatCompletionResponse{
		Choices: []openrouter.Choice{{Message: openrouter.Message{Role: "assistant", Content: text}, FinishReason: "stop"}},
	}
}

func toolResp(id, name, args string) *openrouter.ChatCompletionResponse {
	var tc openrouter.ToolCall
	tc.ID = id
	tc.Type = "function"
	tc.Function.Name = name
	tc.Function.Arguments = args
	return &openrouter.ChatCompletionResponse{
		Choices: []openrouter.Choice{{Message: openrouter.Message{Role: "assistant", ToolCalls: []openrouter.ToolCall{tc}}, FinishReason: "tool_calls"}},
	}
}

func reqWithRole(role string) any {
	return mock.MatchedBy(func(req *openrouter.ChatCompletionRequest) bool {
		for _, m := range req.Messages {
			if m.Role == role {
				return true
			}
		}
		return false
	})
}

func reqContaining(sub string) any {
	return mock.MatchedBy(func(req *openrouter.ChatCompletionRequest) bool {
		for _, m := range req.Messages {
			if strings.Contains(m.Content, sub) {
				return true
			}
		}
		return false
	})
}

func waitForSignal(t *testing.T, ch <-chan struct{}) {
	t.Helper()
	select {
	case <-ch:
	case <-time.After(3 * time.Second):
		require.FailNow(t, "timed out waiting for event")
	}
}

func testApp(t *testing.T, llm agent.Completer, groupID int64) (*app, *mockBot, workspace.Layout) {
	t.Helper()
	layout := workspace.NewLayout(t.TempDir())
	require.NoError(t, layout.EnsureDirs())
	ws := workspace.New(layout)
	reg := &agent.Registry{}
	require.NoError(t, agent.RegisterBuiltinTools(reg, ws))

	state, err := loadState(layout.State)
	require.NoError(t, err)
	bot := newMockBot(t)
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)

	a := newApp(appConfig{
		Bot:         bot,
		LLM:         llm,
		Model:       "test-model",
		Layout:      layout,
		Workspace:   ws,
		Registry:    reg,
		Allowed:     map[int64]struct{}{7: {}},
		GroupID:     groupID,
		PrimaryUser: 7,
		State:       state,
		Root:        ctx,
		IdleDelay:   -1,
		BatchDelay:  -1,
	})
	return a, bot, layout
}

func userMsgUpdate(id, user, chat int64, chatType, text string) telegram.Update {
	return telegram.Update{
		UpdateID: id,
		Message: &telegram.Message{
			MessageID: int(id),
			Text:      text,
			Date:      time.Now().Unix(),
			Chat:      telegram.Chat{ID: chat, Type: chatType},
			From:      &telegram.User{ID: user, Username: "sam"},
		},
	}
}

func TestAllowlistAndGroupAuthorization(t *testing.T) {
	llm := newMockLLM(t)
	llm.On("ChatCompletion", mock.Anything, mock.Anything).Return(textResp("Hi!"), nil).Once()
	a, bot, _ := testApp(t, llm, -100)
	bot.On("SendChatAction", int64(-100), "typing").Return(nil).Maybe()
	bot.On("SendMessage", int64(99), "This bot is private.").Return(nil).Once()
	bot.On("SendMessage", int64(-200), "This bot is private.").Return(nil).Once()
	bot.On("SendReply", int64(-100), "Hi!", 3).Return(nil).Once()

	a.acceptUpdate(userMsgUpdate(1, 8, 99, "private", "intruder"))
	a.acceptUpdate(userMsgUpdate(2, 7, -200, "group", "wrong group"))
	a.acceptUpdate(userMsgUpdate(3, 7, -100, "group", "hello"))
	a.wg.Wait()
}

func TestVoiceNoteTranscribedIntoTurn(t *testing.T) {
	llm := &hearingLLM{mockLLM: newMockLLM(t), transcript: "pick up coffee beans"}
	llm.On("ChatCompletion", mock.Anything, reqContaining("<voice>pick up coffee beans</voice>")).Return(textResp("On it."), nil).Once()

	a, bot, _ := testApp(t, llm, 0)
	bot.On("SendChatAction", int64(7), "typing").Return(nil).Maybe()
	bot.On("DownloadFile", mock.Anything, "v1", mock.Anything, int64(workspace.MaxOutboundBytes)).
		Run(func(args mock.Arguments) {
			require.NoError(t, os.WriteFile(args.String(2), []byte("OggS"), 0o600))
		}).Return(nil).Once()
	bot.On("SendReply", int64(7), "On it.", 1).Return(nil).Once()

	u := telegram.Update{
		UpdateID: 1,
		Message: &telegram.Message{
			MessageID: 1,
			Date:      time.Now().Unix(),
			Chat:      telegram.Chat{ID: 7, Type: "private"},
			From:      &telegram.User{ID: 7, Username: "sam"},
			Voice:     &telegram.Voice{FileID: "v1", FileSize: 4},
		},
	}
	a.acceptUpdate(u)
	a.wg.Wait()
	require.Equal(t, "ogg", llm.format)
}

func TestHeartbeatSlotsMaxReasoningAndLivePreemption(t *testing.T) {
	require.True(t, isHeartbeatSlot(7, 30))
	require.True(t, isHeartbeatSlot(23, 0))
	require.False(t, isHeartbeatSlot(23, 30))
	require.True(t, isNightlyTidySlot(2, 30))
	require.False(t, isNightlyTidySlot(2, 29))

	started := make(chan struct{})
	llm := newMockLLM(t)
	llm.On("ChatCompletion", mock.Anything, reqContaining("[Heartbeat check-in]")).
		Run(func(args mock.Arguments) {
			close(started)
			<-args.Get(0).(context.Context).Done()
		}).Return(nil, context.Canceled).Once()
	llm.On("ChatCompletion", mock.Anything, reqContaining("live msg")).Return(textResp("Live reply."), nil).Once()

	a, bot, layout := testApp(t, llm, 0)
	require.NoError(t, workspace.EnsureFile(layout.HeartbeatMD, agent.DefaultHeartbeatMarkdown))
	bot.On("SendChatAction", int64(7), "typing").Return(nil).Maybe()
	bot.On("SendReply", int64(7), "Live reply.", 1).Return(nil).Once()

	morning := time.Date(2026, time.December, 4, 7, 30, 0, 0, agent.LoadTimezone())
	a.checkScheduleAt(morning)
	waitForSignal(t, started)

	a.acceptUpdate(userMsgUpdate(1, 7, 7, "private", "live msg"))
	a.wg.Wait()

	require.Equal(t, 2, llm.calls())
	require.Equal(t, agent.EffortMax, llm.request(0).Reasoning.Effort)
	require.Equal(t, agent.EffortMax, llm.request(1).Reasoning.Effort)
	require.Len(t, a.state.Threads["7"].Msgs, 2)
}

func TestDueReminderFiresOutsideHeartbeatSlotAndCleansUp(t *testing.T) {
	llm := newMockLLM(t)
	llm.On("ChatCompletion", mock.Anything, reqWithRole("tool")).Return(textResp("Bring screwdriver."), nil).Once()
	llm.On("ChatCompletion", mock.Anything, reqContaining("Due reminder check")).
		Return(toolResp("c1", "edit_file", `{"path":"notes/reminders.md","old_text":"- 2026-12-13 09:00 | @Alex | Screwdriver\n","new_text":""}`), nil).Once()

	a, bot, layout := testApp(t, llm, 0)
	require.NoError(t, os.WriteFile(layout.RemindersMD, []byte("# Reminders\n- 2026-12-13 09:00 | @Alex | Screwdriver\n"), 0o600))
	bot.On("SendMessage", int64(7), "Bring screwdriver.").Return(nil).Once()

	loc := agent.LoadTimezone()
	a.checkScheduleAt(time.Date(2026, time.December, 13, 8, 59, 0, 0, loc))
	a.wg.Wait()
	require.Equal(t, 0, llm.calls())

	a.checkScheduleAt(time.Date(2026, time.December, 13, 9, 0, 0, 0, loc))
	a.wg.Wait()
	require.False(t, hasDueReminder(layout.RemindersMD, time.Date(2026, time.December, 13, 9, 1, 0, 0, loc)))
}

func TestNightlyTidyAndMemoryCommand(t *testing.T) {
	llm := newMockLLM(t)
	llm.On("ChatCompletion", mock.Anything, reqWithRole("tool")).Return(textResp("[[no response]]"), nil).Once()
	llm.On("ChatCompletion", mock.Anything, reqContaining("Nightly memory maintenance")).
		Return(toolResp("c1", "edit_file", `{"path":"MEMORY.md","old_text":"Open: menu\n","new_text":"Done: menu\n"}`), nil).Once()

	a, _, layout := testApp(t, llm, 0)
	require.NoError(t, os.WriteFile(layout.PersonaMD, []byte("Role: CoS\n"), 0o600))
	require.NoError(t, os.WriteFile(layout.MemoryMD, []byte("Open: menu\n"), 0o600))
	a.state.Threads["99"] = agent.Thread{Msgs: []agent.Message{{Role: "user", Sender: "P", Content: "private note"}}}

	night := time.Date(2026, time.October, 15, 2, 30, 0, 0, agent.LoadTimezone())
	a.checkScheduleAt(night)
	a.wg.Wait()

	require.Equal(t, "Done: menu\n", a.workspace.LoadMemory())
	require.Equal(t, "max", llm.request(0).Reasoning.Effort)
	bak, err := os.ReadFile(filepath.Join(layout.MemoryBackups, "MEMORY-2026-10-15.md"))
	require.NoError(t, err)
	require.Equal(t, "Open: menu\n", string(bak))
}

func TestDigestThreadsExcludesUnansweredHeartbeatsAndStaleMessages(t *testing.T) {
	loc := agent.LoadTimezone()
	now := time.Date(2026, time.December, 12, 2, 30, 0, 0, loc)
	staleTime := time.Date(2026, time.November, 15, 20, 0, 0, 0, loc).Format(time.RFC3339)
	recentTime := time.Date(2026, time.December, 11, 21, 0, 0, 0, loc).Format(time.RFC3339)
	hb1 := agent.HeartbeatMarker(time.Date(2026, time.December, 11, 19, 30, 0, 0, loc))
	hb2 := agent.HeartbeatMarker(time.Date(2026, time.December, 11, 23, 0, 0, 0, loc))

	got := digestThreads(map[string]agent.Thread{
		"-100": {Msgs: []agent.Message{
			{Role: agent.RoleUser, Sender: "Preetam", SenderID: 1, Time: staleTime, Content: "month old msg"},
			{Role: agent.RoleAssistant, Content: "month old reply"},
			{Role: agent.RoleUser, Sender: agent.SenderSystem, Time: recentTime, Content: hb1},
			{Role: agent.RoleAssistant, Content: "Call Omni"},
			{Role: agent.RoleUser, Sender: "Preetam", SenderID: 1, Time: recentTime, Content: "skipped"},
			{Role: agent.RoleUser, Sender: agent.SenderSystem, Time: recentTime, Content: hb2},
			{Role: agent.RoleAssistant, Content: "Unanswered nag"},
		}},
		"-200": {Msgs: []agent.Message{
			{Role: agent.RoleUser, Sender: agent.SenderSystem, Time: recentTime, Content: hb2},
			{Role: agent.RoleAssistant, Content: "Monologue"},
		}},
	}, now)
	require.True(t, strings.HasPrefix(got, "\n\nRecent messages from every chat:\n\nChat -100\n"))
	require.Contains(t, got, "Call Omni")
	require.Contains(t, got, "skipped")
	require.NotContains(t, got, "month old msg")
	require.NotContains(t, got, "month old reply")
	require.NotContains(t, got, "Unanswered nag")
	require.NotContains(t, got, "Chat -200")

	// Oversized group chat must not starve a 1:1 chat out of the digest.
	bigLine := strings.Repeat("word ", 400) // ~2KB per line
	bigMsgs := make([]agent.Message, 0, 10)
	for i := range 10 {
		bigMsgs = append(bigMsgs, agent.Message{
			Role: agent.RoleUser, Sender: "Preetam", SenderID: 1, Time: recentTime,
			Content: "TURN-" + string(rune('0'+i)) + " " + bigLine,
		})
	}
	capped := digestThreads(map[string]agent.Thread{
		"-100": {Msgs: bigMsgs},
		"869":  {Msgs: []agent.Message{{Role: agent.RoleUser, Sender: "Preetam", SenderID: 1, Time: recentTime, Content: "private run"}}},
	}, now)
	require.LessOrEqual(t, len(capped), maxDigestBytes)
	require.True(t, strings.HasPrefix(capped, "\n\nRecent messages from every chat:\n\nChat -100\nPreetam: TURN-"))
	require.Contains(t, capped, "TURN-9")
	require.Contains(t, capped, "Chat 869")
	require.Contains(t, capped, "private run")
}

func TestHeartbeatSendsOnlyRecentTailNotFullHistory(t *testing.T) {
	llm := newMockLLM(t)
	llm.On("ChatCompletion", mock.Anything, reqContaining("[Heartbeat check-in]")).Return(textResp("[[no response]]"), nil).Once()

	a, _, layout := testApp(t, llm, 0)
	require.NoError(t, workspace.EnsureFile(layout.HeartbeatMD, agent.DefaultHeartbeatMarkdown))

	// Populate 60 old messages (>24h ago) so the 24-message floor applies.
	loc := agent.LoadTimezone()
	oldStamp := time.Date(2026, time.November, 1, 10, 0, 0, 0, loc).Format(time.RFC3339)
	msgs := make([]agent.Message, 0, 60)
	for i := range 30 {
		msgs = append(msgs,
			agent.Message{Role: "user", Sender: "P", Time: oldStamp, Content: "old msg " + string(rune('A'+i%26))},
			agent.Message{Role: "assistant", Content: "old reply"},
		)
	}
	a.state.Threads["7"] = agent.Thread{Msgs: msgs}

	a.checkScheduleAt(time.Date(2026, time.December, 12, 7, 30, 0, 0, loc))
	a.wg.Wait()

	// system + <=24 history + memory + heartbeat prompt <= 27 messages.
	require.LessOrEqual(t, len(llm.request(0).Messages), systemTurnHistoryMax+3)
	// Full 60-message history remains intact on disk for interactive chat.
	require.Len(t, a.state.Threads["7"].Msgs, 60)
}

func TestRecentTailKeepsFullBusyDayBeyond24Messages(t *testing.T) {
	loc := agent.LoadTimezone()
	now := time.Date(2026, time.December, 12, 19, 30, 0, 0, loc)
	oldStamp := now.Add(-72 * time.Hour).Format(time.RFC3339)
	todayStamp := now.Add(-6 * time.Hour).Format(time.RFC3339)

	msgs := make([]agent.Message, 0, 32)
	msgs = append(msgs,
		agent.Message{Role: agent.RoleUser, Sender: "P", Time: oldStamp, Content: "days ago"},
		agent.Message{Role: agent.RoleAssistant, Content: "old reply"},
	)
	for range 15 {
		msgs = append(msgs,
			agent.Message{Role: agent.RoleUser, Sender: "P", Time: todayStamp, Content: "busy today"},
			agent.Message{Role: agent.RoleAssistant, Content: "ok"},
		)
	}
	got := recentTailFromUser(msgs, now, 24*time.Hour, 24)
	require.Len(t, got, 30)
	require.Equal(t, "busy today", got[0].Content)
}

func TestIdleConsolidationFiresAfterSilenceOnWarmTranscript(t *testing.T) {
	done := make(chan struct{})
	llm := newMockLLM(t)
	llm.On("ChatCompletion", mock.Anything, reqContaining("bought milk")).Return(textResp("Got it."), nil).Once()
	llm.On("ChatCompletion", mock.Anything, reqWithRole("tool")).
		Run(func(mock.Arguments) { close(done) }).
		Return(textResp("[[no response]]"), nil).Once()
	llm.On("ChatCompletion", mock.Anything, reqContaining("Post-chat memory consolidation")).
		Return(toolResp("c1", "edit_file", `{"path":"MEMORY.md","old_text":"Open: milk\n","new_text":"Done: milk\n"}`), nil).Once()

	a, bot, layout := testApp(t, llm, 0)
	a.idleDelay = 20 * time.Millisecond
	require.NoError(t, os.WriteFile(layout.MemoryMD, []byte("Open: milk\n"), 0o600))
	bot.On("SendChatAction", int64(7), "typing").Return(nil).Maybe()
	bot.On("SendReply", int64(7), "Got it.", 1).Return(nil).Once()

	a.acceptUpdate(userMsgUpdate(1, 7, 7, "private", "bought milk"))
	waitForSignal(t, done)
	a.wg.Wait()

	require.Equal(t, "Done: milk\n", a.workspace.LoadMemory())
	// Idle consolidation saw the exact prior user+assistant turn (warm prefix cache) and did not persist itself.
	req := llm.request(1)
	require.Equal(t, "max", req.Reasoning.Effort)
	require.GreaterOrEqual(t, len(req.Messages), 5)
	require.Len(t, a.state.Threads["7"].Msgs, 2)
}

func TestInboundBurstCoalescesIntoSingleTurn(t *testing.T) {
	llm := newMockLLM(t)
	llm.On("ChatCompletion", mock.Anything, reqContaining("spring onions")).Return(textResp("Added both."), nil).Once()

	a, bot, _ := testApp(t, llm, 0)
	a.batchDelay = 25 * time.Millisecond
	bot.On("SendChatAction", int64(7), "typing").Return(nil).Maybe()
	bot.On("SendReply", int64(7), "Added both.", 2).Return(nil).Once()

	a.acceptUpdate(userMsgUpdate(1, 7, 7, "private", "add spring onions"))
	a.acceptUpdate(userMsgUpdate(2, 7, 7, "private", "and chicken"))
	time.Sleep(80 * time.Millisecond)
	a.wg.Wait()

	require.Equal(t, 1, llm.calls(), "two rapid messages should coalesce into one LLM turn")
	req := llm.request(0)
	var sawBoth int
	for _, m := range req.Messages {
		if strings.Contains(m.Content, "spring onions") || strings.Contains(m.Content, "and chicken") {
			sawBoth++
		}
	}
	require.Equal(t, 2, sawBoth)
}

func TestCancelClearsBufferedBatchAndBlocksHeartbeat(t *testing.T) {
	llm := newMockLLM(t)
	a, bot, _ := testApp(t, llm, 0)
	a.batchDelay = 200 * time.Millisecond
	bot.On("SendMessage", int64(7), "Cancelled.").Return(nil).Once()

	a.acceptUpdate(userMsgUpdate(1, 7, 7, "private", "nevermind"))
	// A scheduled heartbeat firing during the batch window must see the chat as busy.
	loc := agent.LoadTimezone()
	a.checkHeartbeatAt(time.Date(2026, time.December, 12, 12, 0, 0, 0, loc))
	a.acceptUpdate(userMsgUpdate(2, 7, 7, "private", "/cancel"))
	a.wg.Wait()

	require.Equal(t, 0, llm.calls())
}

func TestHeartbeatRetryCooldownPreventsStorm(t *testing.T) {
	llm := newMockLLM(t)
	llm.On("ChatCompletion", mock.Anything, mock.Anything).Return(nil, errors.New("upstream 503")).Once()

	a, _, _ := testApp(t, llm, 0)
	loc := agent.LoadTimezone()
	t0 := time.Date(2026, time.December, 12, 12, 0, 0, 0, loc)
	a.checkHeartbeatAt(t0)
	a.wg.Wait()
	// Immediate retries inside the 10-minute cooldown must be suppressed.
	a.checkHeartbeatAt(t0.Add(time.Minute))
	a.checkHeartbeatAt(t0.Add(5 * time.Minute))
	a.wg.Wait()

	require.Equal(t, 1, llm.calls())
}

func TestPrivateDailyReminderRoutesTo1on1AndFiresOncePerDay(t *testing.T) {
	llm := newMockLLM(t)
	llm.On("ChatCompletion", mock.Anything, reqContaining("Target chat: chat:7")).Return(textResp("Read 1 page tonight."), nil).Once()

	a, bot, layout := testApp(t, llm, -100)
	require.NoError(t, os.WriteFile(layout.RemindersMD, []byte("- daily 21:30 | chat:7 | Read 1 page\n"), 0o600))
	// Must deliver to private chat 7, not primary group -100.
	bot.On("SendMessage", int64(7), "Read 1 page tonight.").Return(nil).Once()

	loc := agent.LoadTimezone()
	a.checkScheduleAt(time.Date(2026, time.December, 12, 21, 29, 0, 0, loc))
	a.wg.Wait()
	require.Equal(t, 0, llm.calls())

	a.checkScheduleAt(time.Date(2026, time.December, 12, 21, 30, 0, 0, loc))
	a.wg.Wait()
	require.Equal(t, 1, llm.calls())

	// Even past the 10m cooldown inside the 30m window, daily rule must not fire a second time today.
	a.checkScheduleAt(time.Date(2026, time.December, 12, 21, 45, 0, 0, loc))
	a.wg.Wait()
	require.Equal(t, 1, llm.calls())
}

func TestPrivateChatsStayPrivate(t *testing.T) {
	loc := agent.LoadTimezone()

	t.Run("a private reminder fires only in its own chat", func(t *testing.T) {
		llm := newMockLLM(t)
		llm.On("ChatCompletion", mock.Anything, reqContaining("Pick up the necklace")).Return(textResp("Necklace today."), nil).Once()

		a, bot, layout := testApp(t, llm, -100)
		_, err := a.workspace.Write("private/7/notes/reminders.md", "- 2026-12-13 09:00 | Pick up the necklace\n")
		require.NoError(t, err)
		require.NoError(t, os.WriteFile(layout.RemindersMD, []byte("# Reminders\n"), 0o600))
		bot.On("SendMessage", int64(7), "Necklace today.").Return(nil).Once()

		a.checkScheduleAt(time.Date(2026, time.December, 13, 9, 0, 0, 0, loc))
		a.wg.Wait()

		require.Equal(t, 1, llm.calls())
	})

	t.Run("a memory pass reads the group and its own chat only", func(t *testing.T) {
		threads := map[string]agent.Thread{"-100": {}, "7": {}, "8": {}}

		group := visibleThreads(threads, -100)
		require.Len(t, group, 1)
		require.Contains(t, group, "-100")

		own := visibleThreads(threads, 7)
		require.Len(t, own, 2)
		require.Contains(t, own, "7")
		require.NotContains(t, own, "8")
	})

	t.Run("a file sent in a private chat is saved where the group cannot open it", func(t *testing.T) {
		llm := newMockLLM(t)
		llm.On("ChatCompletion", mock.Anything, reqContaining(`path="private/7/inbox/1-plan.txt"`)).Return(textResp("Got it."), nil).Once()

		a, bot, layout := testApp(t, llm, -100)
		bot.On("SendChatAction", int64(7), "typing").Return(nil).Maybe()
		bot.On("DownloadFile", mock.Anything, "f1", filepath.Join(layout.Root, "private", "7", "inbox", "1-plan.txt"), mock.Anything).
			Run(func(args mock.Arguments) {
				require.NoError(t, os.WriteFile(args.String(2), []byte("plan"), 0o600))
			}).Return(nil).Once()
		bot.On("SendReply", int64(7), "Got it.", 1).Return(nil).Once()

		a.acceptUpdate(telegram.Update{UpdateID: 1, Message: &telegram.Message{
			MessageID: 1,
			Date:      time.Date(2026, time.December, 13, 9, 0, 0, 0, loc).Unix(),
			Chat:      telegram.Chat{ID: 7, Type: "private"},
			From:      &telegram.User{ID: 7, Username: "sam"},
			Document:  &telegram.Document{FileID: "f1", FileName: "plan.txt", FileSize: 4},
		}})
		a.wg.Wait()

		require.False(t, workspace.Access{ChatID: -100}.CanRead("private/7/inbox/1-plan.txt"))
	})
}
