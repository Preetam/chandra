package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/jpeg"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/Preetam/chandra/openrouter"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"
)

// mockLLM is the scripted model. Expectations decide what each completion returns.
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

// expectToolThenText scripts one tool call, then a text reply once the tool result is in the history.
func expectToolThenText(m *mockLLM, id, name, args, final string) {
	m.On("ChatCompletion", mock.Anything, requestWithRole("tool")).Return(textResp(final), nil).Once()
	m.On("ChatCompletion", mock.Anything, mock.Anything).Return(toolResp(id, name, args), nil).Once()
}

func expectText(m *mockLLM, text string) {
	m.On("ChatCompletion", mock.Anything, mock.Anything).Return(textResp(text), nil).Once()
}

func requestWithRole(role string) any {
	return mock.MatchedBy(func(req *openrouter.ChatCompletionRequest) bool {
		for _, msg := range req.Messages {
			if msg.Role == role {
				return true
			}
		}
		return false
	})
}

func requestContaining(substr string) any {
	return mock.MatchedBy(func(req *openrouter.ChatCompletionRequest) bool {
		return strings.Contains(requestText(*req), substr)
	})
}

func requestText(req openrouter.ChatCompletionRequest) string {
	var b strings.Builder
	for _, msg := range req.Messages {
		b.WriteString(msg.Content)
		b.WriteByte('\n')
	}
	return b.String()
}

func textResp(content string) *openrouter.ChatCompletionResponse {
	return &openrouter.ChatCompletionResponse{
		Choices: []openrouter.Choice{{
			FinishReason: "stop",
			Message:      openrouter.Message{Role: "assistant", Content: content},
		}},
	}
}

func toolResp(id, name, args string) *openrouter.ChatCompletionResponse {
	return &openrouter.ChatCompletionResponse{
		Choices: []openrouter.Choice{{
			FinishReason: "tool_calls",
			Message: openrouter.Message{
				Role: "assistant",
				ToolCalls: []openrouter.ToolCall{{
					ID:       id,
					Type:     "function",
					Function: openrouter.FunctionCall{Name: name, Arguments: args},
				}},
			},
		}},
	}
}

// mockBot is the Telegram seam. Tests declare the sends they expect.
type mockBot struct {
	mock.Mock
	payload []byte
}

func newMockBot(t *testing.T) *mockBot {
	t.Helper()
	b := &mockBot{}
	b.Test(t)
	b.On("SendChatAction", mock.Anything, "typing").Return(nil).Maybe()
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
	if err := b.Called(ctx, fileID, dest, maxBytes).Error(0); err != nil {
		return err
	}
	payload := b.payload
	if len(payload) == 0 {
		payload = []byte("file-bytes")
	}
	return os.WriteFile(dest, payload, 0o600)
}

func textContaining(substr string) any {
	return mock.MatchedBy(func(s string) bool {
		return strings.Contains(s, substr)
	})
}

func waitForCall(t *testing.T, done <-chan struct{}) {
	t.Helper()
	select {
	case <-done:
	case <-time.After(3 * time.Second):
		require.FailNow(t, "timed out waiting for Telegram")
	}
}

func testLayout(t *testing.T) DataLayout {
	t.Helper()
	root := t.TempDir()
	layout := DataLayout{
		Root:           root,
		State:          filepath.Join(root, "state.json"),
		Inbox:          filepath.Join(root, "inbox"),
		Notes:          filepath.Join(root, "notes"),
		PersonaMD:      filepath.Join(root, "PERSONA.md"),
		MemoryMD:       filepath.Join(root, "MEMORY.md"),
		HeartbeatMD:    filepath.Join(root, "HEARTBEAT.md"),
		RemindersMD:    filepath.Join(root, "notes", "reminders.md"),
		PersonaBackups: filepath.Join(root, "backups", "persona"),
		MemoryBackups:  filepath.Join(root, "backups", "memory"),
	}
	if err := layout.EnsureDirs(); err != nil {
		t.Fatal(err)
	}
	return layout
}

func newTestApp(t *testing.T, layout DataLayout, allowed int64, reg *Registry, llm completer) (*app, *mockBot) {
	t.Helper()
	ws := NewWorkspace(layout.Root)
	if reg == nil {
		reg = &Registry{}
		if err := registerBuiltinTools(reg, layout, ws); err != nil {
			t.Fatal(err)
		}
	}
	bot := newMockBot(t)
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	state, err := layout.LoadState()
	if err != nil {
		t.Fatal(err)
	}
	return newApp(appConfig{
		Bot:         bot,
		LLM:         llm,
		Model:       "test-model",
		Layout:      layout,
		Workspace:   ws,
		Registry:    reg,
		Allowed:     map[int64]struct{}{allowed: {}},
		PrimaryUser: allowed,
		State:       state,
		Root:        ctx,
	}), bot
}

func userUpdate(id, user int64, text string) Update {
	return Update{
		UpdateID: id,
		Message: &Message{
			MessageID: int(id),
			Text:      text,
			Date:      time.Now().Unix(),
			Chat:      Chat{ID: user, Type: "private"},
			From:      &User{ID: user, Username: "preetam"},
		},
	}
}

func TestToolResultKeepsCallID(t *testing.T) {
	llm := newMockLLM(t)
	expectToolThenText(llm, "call_abc", "echo", `{"text":"hi"}`, "the tool said hi")
	reg := &Registry{}
	require.NoError(t, reg.Register(Tool{
		Name: "echo", Parameters: optionalProps(),
		Handler: func(_ context.Context, _ map[string]any) (string, error) {
			return "hi", nil
		},
	}))
	thread := ChatThread{Msgs: []Msg{{Role: "user", Content: "say hi"}}}
	env := InboundEnvelope{Timestamp: time.Now(), ChatID: 1, Sender: "p", Channel: "telegram"}
	_, reply, _, err := chatWithTools(context.Background(), llm, "m", thread, env, reg, "", "", "")
	require.NoError(t, err)
	require.Equal(t, "the tool said hi", reply)
	llm.AssertNumberOfCalls(t, "ChatCompletion", 2)
	req := llm.request(1)
	var toolMsg *openrouter.Message
	for i := range req.Messages {
		m := &req.Messages[i]
		if m.Role == "tool" {
			toolMsg = m
		}
	}
	require.NotNil(t, toolMsg)
	require.Equal(t, "call_abc", toolMsg.ToolCallID)
	require.Equal(t, "hi", toolMsg.Content)
}

func TestToolErrorIsReturnedToModel(t *testing.T) {
	llm := newMockLLM(t)
	expectToolThenText(llm, "call_err", "echo", `{}`, "it failed")
	reg := &Registry{}
	require.NoError(t, reg.Register(Tool{
		Name: "echo", Parameters: optionalProps(),
		Handler: func(_ context.Context, _ map[string]any) (string, error) {
			return "", fmt.Errorf("disk full")
		},
	}))
	thread := ChatThread{Msgs: []Msg{{Role: "user", Content: "go"}}}
	_, reply, _, err := chatWithTools(context.Background(), llm, "m", thread, InboundEnvelope{Timestamp: time.Now()}, reg, "", "", "")
	require.NoError(t, err)
	require.Equal(t, "it failed", reply)
	require.Contains(t, requestText(llm.request(1)), "disk full")
}

func TestInvalidToolArgsAreNotRetried(t *testing.T) {
	calls := 0
	llm := newMockLLM(t)
	expectToolThenText(llm, "call_bad", "echo", `not-json`, "bad args")
	reg := &Registry{}
	require.NoError(t, reg.Register(Tool{
		Name: "echo", Parameters: optionalProps(),
		Handler: func(_ context.Context, _ map[string]any) (string, error) {
			calls++
			return "nope", nil
		},
	}))
	_, _, _, err := chatWithTools(context.Background(), llm, "m", ChatThread{Msgs: []Msg{{Role: "user", Content: "go"}}}, InboundEnvelope{Timestamp: time.Now()}, reg, "", "", "")
	require.NoError(t, err)
	require.Zero(t, calls)
	require.Contains(t, requestText(llm.request(1)), "invalid arguments")
}

func TestToolLoopBound(t *testing.T) {
	calls := 0
	llm := newMockLLM(t)
	llm.On("ChatCompletion", mock.Anything, mock.Anything).Return(toolResp("call_loop", "echo", `{}`), nil).Times(maxToolRoundLoops)
	reg := &Registry{}
	require.NoError(t, reg.Register(Tool{
		Name: "echo", Parameters: optionalProps(),
		Handler: func(_ context.Context, _ map[string]any) (string, error) {
			calls++
			return "again", nil
		},
	}))
	_, _, _, err := chatWithTools(context.Background(), llm, "m", ChatThread{Msgs: []Msg{{Role: "user", Content: "go"}}}, InboundEnvelope{Timestamp: time.Now()}, reg, "", "", "")
	require.Error(t, err)
	require.Contains(t, err.Error(), "exceeded")
	require.Equal(t, maxToolRoundLoops, calls)
}

func TestFollowUpKeepsContext(t *testing.T) {
	llm := newMockLLM(t)
	llm.On("ChatCompletion", mock.Anything, mock.Anything).Return(textResp("noted"), nil).Times(2)
	reg := &Registry{}
	env := InboundEnvelope{Timestamp: time.Now(), ChatID: 9, MessageID: 1, Sender: "p", Channel: "telegram"}
	thread := ChatThread{Msgs: []Msg{{Role: "user", Content: "the color is blue"}}}
	msgs, _, _, err := chatWithTools(context.Background(), llm, "m", thread, env, reg, "", "", "")
	require.NoError(t, err)
	thread.Msgs = append(thread.Msgs, msgs...)
	thread.Msgs = append(thread.Msgs, Msg{Role: "user", Content: "what color?"})
	_, _, _, err = chatWithTools(context.Background(), llm, "m", thread, env, reg, "", "", "")
	require.NoError(t, err)
	followUp := requestText(llm.request(1))
	require.Contains(t, followUp, "the color is blue")
	require.Contains(t, followUp, "noted")
}

func TestConfirmDoesNotRunUntilCommand(t *testing.T) {
	calls := 0
	llm := newMockLLM(t)
	expectToolThenText(llm, "call_buy", "buy", `{"item":"tea"}`, "Reply /confirm to buy the tea.")
	reg := &Registry{}
	require.NoError(t, reg.Register(Tool{
		Name: "buy", Confirm: true, Parameters: optionalProps(),
		Handler: func(_ context.Context, _ map[string]any) (string, error) {
			calls++
			return "bought tea", nil
		},
	}))
	_, reply, pending, err := chatWithTools(context.Background(), llm, "m", ChatThread{Msgs: []Msg{{Role: "user", Content: "buy tea"}}}, InboundEnvelope{Timestamp: time.Now()}, reg, "", "", "")
	require.NoError(t, err)
	require.Zero(t, calls)
	require.NotNil(t, pending)
	require.Equal(t, "buy", pending.Name)
	require.Contains(t, pending.Args, "tea")
	require.Contains(t, reply, "/confirm")
}

func TestBuiltinToolsRegistered(t *testing.T) {
	layout := testLayout(t)
	reg := &Registry{}
	if err := registerBuiltinTools(reg, layout, NewWorkspace(layout.Root)); err != nil {
		t.Fatal(err)
	}
	names := map[string]bool{}
	for _, d := range reg.Definitions() {
		names[d.Function.Name] = true
	}
	for _, name := range []string{"list_files", "read_file", "write_file", "edit_file", "send_file"} {
		if !names[name] {
			t.Fatalf("missing %s in %v", name, names)
		}
	}
	for _, legacy := range []string{"write_always", "edit_always", "read_always", "read_memory", "edit_memory", "read_persona", "edit_persona", "update_daily_memory"} {
		if names[legacy] {
			t.Fatalf("legacy tool %s still registered: %v", legacy, names)
		}
	}
}

func TestResolveDataFileRejectsEscape(t *testing.T) {
	root := t.TempDir()
	outsideDir := t.TempDir()
	secret := filepath.Join(outsideDir, "secret.txt")
	if err := os.WriteFile(secret, []byte("nope"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "ok.txt"), []byte("yes"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(secret, filepath.Join(root, "leak")); err != nil {
		t.Fatal(err)
	}
	if _, err := resolveDataFile(root, "ok.txt"); err != nil {
		t.Fatal(err)
	}
	for _, rel := range []string{"../secret.txt", filepath.Join("..", filepath.Base(outsideDir), "secret.txt"), "leak", "/etc/passwd"} {
		if _, err := resolveDataFile(root, rel); err == nil {
			t.Fatalf("accepted %s", rel)
		}
	}
}

func TestSplitTelegramText(t *testing.T) {
	body := strings.Repeat("a", 2500) + "\n" + strings.Repeat("b", 2500)
	parts := splitTelegramText(body, telegramSplitLen)
	if len(parts) < 2 {
		t.Fatalf("parts %d", len(parts))
	}
	for _, p := range parts {
		if len(p) > telegramSplitLen {
			t.Fatalf("part len %d", len(p))
		}
	}
	joined := strings.Join(parts, "")
	if !strings.Contains(joined, "aaa") || !strings.Contains(joined, "bbb") {
		t.Fatal("split dropped text")
	}
	multi := strings.Repeat("界", 2000)
	for _, p := range splitTelegramText(multi, 100) {
		if !strings.Contains(p, "界") && p != "" {
			t.Fatalf("split a rune: %q", p)
		}
	}
}

func TestTelegramHTML(t *testing.T) {
	got := telegramHTML("Hello *world* and _there_.\n# A title\n**strong**\nsender_id stays\n<a>")
	for _, want := range []string{"<b>world</b>", "<i>there</i>", "<b>A title</b>", "<b>strong</b>", "sender_id stays", "&lt;a&gt;"} {
		if !strings.Contains(got, want) {
			t.Fatalf("missing %q in %q", want, got)
		}
	}
	if strings.Contains(got, "#") || strings.Contains(got, "**") {
		t.Fatal(got)
	}
	mention := telegramHTML("[[Alex|1000000001]], the cake is pink")
	if !strings.Contains(mention, `<a href="tg://user?id=1000000001">Alex</a>`) || strings.Contains(mention, "[[") {
		t.Fatal(mention)
	}
	if telegramPlain("[[Alex|1000000001]] said *hi*") != "Alex said *hi*" {
		t.Fatal(telegramPlain("[[Alex|1000000001]] said *hi*"))
	}
}

func TestSendMessageFallsBackWhenHTMLIsRejected(t *testing.T) {
	var bodies []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		bodies = append(bodies, fmt.Sprint(body["parse_mode"])+" "+fmt.Sprint(body["text"]))
		if body["parse_mode"] == "HTML" {
			_, _ = fmt.Fprint(w, `{"ok":false,"description":"Bad Request: can't parse entities"}`)
			return
		}
		_, _ = fmt.Fprint(w, `{"ok":true}`)
	}))
	t.Cleanup(srv.Close)
	bot := &TelegramBot{Token: "token", BaseURL: srv.URL}
	if err := bot.SendMessage(1, "Hello *world*"); err != nil {
		t.Fatal(err)
	}
	if len(bodies) != 2 || !strings.Contains(bodies[0], "HTML") || !strings.Contains(bodies[1], "Hello *world*") {
		t.Fatalf("bodies %v", bodies)
	}
}

func TestCommandOf(t *testing.T) {
	if commandOf("/Cancel@ChandraBot now") != "cancel" {
		t.Fatal(commandOf("/Cancel@ChandraBot now"))
	}
	if commandOf("cancel") != "" {
		t.Fatal("bare word is not a command")
	}
}

func TestParseUserID(t *testing.T) {
	id, err := parseUserID("1000000002")
	if err != nil || id != 1000000002 {
		t.Fatalf("id %d err %v", id, err)
	}
	if _, err := parseUserID(""); err == nil {
		t.Fatal("empty should fail")
	}
	if _, err := parseUserID("0"); err == nil {
		t.Fatal("zero should fail")
	}
}

func TestUnauthorizedRejected(t *testing.T) {
	layout := testLayout(t)
	llm := newMockLLM(t)
	app, bot := newTestApp(t, layout, 7, nil, llm)
	bot.On("SendMessage", mock.Anything, textContaining("This bot is private.")).Return(nil).Times(2)
	app.acceptUpdate(userUpdate(1, 8, "hello"))
	group := userUpdate(2, 7, "hello from a group")
	group.Message.Chat.Type = "group"
	group.Message.Chat.ID = 99
	app.acceptUpdate(group)
	llm.AssertNumberOfCalls(t, "ChatCompletion", 0)
}

func TestParseAccessList(t *testing.T) {
	ids, err := parseUserIDs("7, 8")
	if err != nil || len(ids) != 2 {
		t.Fatalf("ids %v err %v", ids, err)
	}
	if _, err := parseUserIDs(""); err == nil {
		t.Fatal("empty list should fail")
	}
	if _, err := parseUserIDs("7,0"); err == nil {
		t.Fatal("zero should fail")
	}
	group, err := parseGroupID("")
	if err != nil || group != 0 {
		t.Fatalf("empty group %d err %v", group, err)
	}
	group, err = parseGroupID("-100123")
	if err != nil || group != -100123 {
		t.Fatalf("group %d err %v", group, err)
	}
	if _, err := parseGroupID("99"); err == nil {
		t.Fatal("positive group id should fail")
	}
}

func TestGroupChatIsSharedByAllowedUsers(t *testing.T) {
	layout := testLayout(t)
	llm := newMockLLM(t)
	llm.On("ChatCompletion", mock.Anything, requestContaining("what color")).Return(textResp("blue"), nil).Once()
	llm.On("ChatCompletion", mock.Anything, mock.Anything).Return(textResp("noted"), nil).Once()
	app, bot := newTestApp(t, layout, 7, nil, llm)
	app.allowed[8] = struct{}{}
	app.groupID = -100
	noted := make(chan struct{})
	blue := make(chan struct{})
	bot.On("SendReply", mock.Anything, textContaining("noted"), mock.Anything).Return(nil).Once().Run(func(mock.Arguments) { close(noted) })
	bot.On("SendReply", mock.Anything, textContaining("blue"), mock.Anything).Return(nil).Once().Run(func(mock.Arguments) { close(blue) })
	bot.On("SendMessage", mock.Anything, textContaining("This bot is private.")).Return(nil).Times(2)

	first := userUpdate(1, 7, "the color is blue")
	first.Message.Chat.ID = -100
	first.Message.Chat.Type = "supergroup"
	app.acceptUpdate(first)
	waitForCall(t, noted)

	second := userUpdate(2, 8, "what color?")
	second.Message.Chat.ID = -100
	second.Message.Chat.Type = "supergroup"
	second.Message.From.Username = "wife"
	app.acceptUpdate(second)
	waitForCall(t, blue)

	other := userUpdate(3, 7, "hello from another group")
	other.Message.Chat.ID = -200
	other.Message.Chat.Type = "group"
	app.acceptUpdate(other)

	stranger := userUpdate(4, 9, "hello")
	stranger.Message.Chat.ID = -100
	stranger.Message.Chat.Type = "supergroup"
	app.acceptUpdate(stranger)

	llm.AssertNumberOfCalls(t, "ChatCompletion", 2)
	saw := requestText(llm.request(1))
	require.Contains(t, saw, `sender="preetam"`)
	require.Contains(t, saw, `sender="wife"`)
	require.Contains(t, saw, `sender_id="7"`)
	require.Contains(t, saw, `sender_id="8"`)
}

func TestDuplicateUpdateRunsOnce(t *testing.T) {
	layout := testLayout(t)
	llm := newMockLLM(t)
	llm.On("ChatCompletion", mock.Anything, mock.Anything).Return(textResp("once"), nil).Once()
	app, bot := newTestApp(t, layout, 7, nil, llm)
	sent := make(chan struct{})
	bot.On("SendReply", mock.Anything, textContaining("once"), mock.Anything).Return(nil).Once().Run(func(mock.Arguments) { close(sent) })
	app.acceptUpdate(userUpdate(5, 7, "hello"))
	waitForCall(t, sent)
	app.acceptUpdate(userUpdate(5, 7, "hello"))
	llm.AssertNumberOfCalls(t, "ChatCompletion", 1)
}

func TestQueueThenFollowUp(t *testing.T) {
	layout := testLayout(t)
	entered := make(chan struct{}, 2)
	release := make(chan struct{})
	reg := &Registry{}
	if err := reg.Register(Tool{
		Name: "block", Parameters: optionalProps(),
		Handler: func(ctx context.Context, _ map[string]any) (string, error) {
			entered <- struct{}{}
			select {
			case <-ctx.Done():
				return "", ctx.Err()
			case <-release:
				return "ok", nil
			}
		},
	}); err != nil {
		t.Fatal(err)
	}
	llm := newMockLLM(t)
	llm.On("ChatCompletion", mock.Anything, requestWithRole("tool")).Return(textResp("done"), nil).Times(2)
	llm.On("ChatCompletion", mock.Anything, mock.Anything).Return(toolResp("call_block", "block", `{}`), nil).Once()
	app, bot := newTestApp(t, layout, 7, reg, llm)
	replies := make(chan struct{}, 2)
	bot.On("SendReply", mock.Anything, textContaining("done"), mock.Anything).Return(nil).Times(2).Run(func(mock.Arguments) {
		replies <- struct{}{}
	})
	app.acceptUpdate(userUpdate(1, 7, "first"))
	<-entered
	app.acceptUpdate(userUpdate(2, 7, "second"))
	require.Equal(t, 1, llm.calls(), "queued message started a second turn early")
	close(release)
	waitForCall(t, replies)
	waitForCall(t, replies)
}

func TestCancelStopsActiveTurn(t *testing.T) {
	layout := testLayout(t)
	entered := make(chan struct{})
	reg := &Registry{}
	if err := reg.Register(Tool{
		Name: "block", Parameters: optionalProps(),
		Handler: func(ctx context.Context, _ map[string]any) (string, error) {
			close(entered)
			<-ctx.Done()
			return "", ctx.Err()
		},
	}); err != nil {
		t.Fatal(err)
	}
	llm := newMockLLM(t)
	llm.On("ChatCompletion", mock.Anything, mock.Anything).Return(toolResp("call_block", "block", `{}`), nil).Once()
	app, bot := newTestApp(t, layout, 7, reg, llm)
	cancelled := make(chan struct{})
	bot.On("SendMessage", mock.Anything, textContaining("Cancelled.")).Return(nil).Once().Run(func(mock.Arguments) { close(cancelled) })
	app.acceptUpdate(userUpdate(1, 7, "start work"))
	<-entered
	app.acceptUpdate(userUpdate(2, 7, "/cancel"))
	waitForCall(t, cancelled)
}

func TestResetClearsConversation(t *testing.T) {
	layout := testLayout(t)
	entered := make(chan struct{})
	reg := &Registry{}
	if err := reg.Register(Tool{
		Name: "block", Parameters: optionalProps(),
		Handler: func(ctx context.Context, _ map[string]any) (string, error) {
			close(entered)
			<-ctx.Done()
			return "", ctx.Err()
		},
	}); err != nil {
		t.Fatal(err)
	}
	llm := newMockLLM(t)
	llm.On("ChatCompletion", mock.Anything, mock.Anything).Return(toolResp("call_block", "block", `{}`), nil).Once()
	app, bot := newTestApp(t, layout, 7, reg, llm)
	cleared := make(chan struct{})
	bot.On("SendMessage", mock.Anything, textContaining("Conversation cleared.")).Return(nil).Once().Run(func(mock.Arguments) { close(cleared) })
	app.acceptUpdate(userUpdate(1, 7, "remember this secret phrase"))
	<-entered
	app.acceptUpdate(userUpdate(2, 7, "/reset"))
	waitForCall(t, cleared)
	require.Eventually(t, func() bool { return app.busyCount() == 0 }, 3*time.Second, 5*time.Millisecond)
	loaded, err := loadState(layout.State)
	require.NoError(t, err)
	thread := loaded.Threads["7"]
	require.Empty(t, thread.Msgs)
	require.Nil(t, thread.Pending)
}

func TestConfirmCommandRunsOnce(t *testing.T) {
	layout := testLayout(t)
	calls := 0
	var mu sync.Mutex
	reg := &Registry{}
	if err := reg.Register(Tool{
		Name: "buy", Confirm: true, Parameters: optionalProps(),
		Handler: func(_ context.Context, _ map[string]any) (string, error) {
			mu.Lock()
			calls++
			mu.Unlock()
			return "bought tea", nil
		},
	}); err != nil {
		t.Fatal(err)
	}
	llm := newMockLLM(t)
	expectToolThenText(llm, "call_buy", "buy", `{"item":"tea"}`, "Reply /confirm to buy the tea.")
	app, bot := newTestApp(t, layout, 7, reg, llm)
	asked := make(chan struct{})
	bought := make(chan struct{})
	idle := make(chan struct{})
	bot.On("SendReply", mock.Anything, textContaining("/confirm"), mock.Anything).Return(nil).Once().Run(func(mock.Arguments) { close(asked) })
	bot.On("SendReply", mock.Anything, textContaining("bought tea"), mock.Anything).Return(nil).Once().Run(func(mock.Arguments) { close(bought) })
	bot.On("SendMessage", mock.Anything, textContaining("Nothing is waiting for confirmation.")).Return(nil).Once().Run(func(mock.Arguments) { close(idle) })
	app.acceptUpdate(userUpdate(1, 7, "buy tea"))
	waitForCall(t, asked)
	mu.Lock()
	require.Zero(t, calls)
	mu.Unlock()
	app.acceptUpdate(userUpdate(2, 7, "/confirm"))
	waitForCall(t, bought)
	app.acceptUpdate(userUpdate(3, 7, "/confirm"))
	waitForCall(t, idle)
	mu.Lock()
	defer mu.Unlock()
	require.Equal(t, 1, calls)
}

func TestConversationSurvivesRestart(t *testing.T) {
	layout := testLayout(t)
	llm := newMockLLM(t)
	llm.On("ChatCompletion", mock.Anything, mock.Anything).Return(textResp("noted"), nil).Once()
	app, bot := newTestApp(t, layout, 7, nil, llm)
	noted := make(chan struct{})
	bot.On("SendReply", mock.Anything, textContaining("noted"), mock.Anything).Return(nil).Once().Run(func(mock.Arguments) { close(noted) })
	app.acceptUpdate(userUpdate(1, 7, "the color is blue"))
	waitForCall(t, noted)

	llm2 := newMockLLM(t)
	llm2.On("ChatCompletion", mock.Anything, requestContaining("the color is blue")).Return(textResp("blue"), nil).Once()
	app2, bot2 := newTestApp(t, layout, 7, nil, llm2)
	blue := make(chan struct{})
	bot2.On("SendReply", mock.Anything, textContaining("blue"), mock.Anything).Return(nil).Once().Run(func(mock.Arguments) { close(blue) })
	app2.acceptUpdate(userUpdate(2, 7, "what color?"))
	waitForCall(t, blue)
}

func TestSendFileFromTool(t *testing.T) {
	layout := testLayout(t)
	note := filepath.Join(layout.Inbox, "1-notes.txt")
	if err := os.MkdirAll(layout.Inbox, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(note, []byte("shipped it"), 0o600); err != nil {
		t.Fatal(err)
	}
	llm := newMockLLM(t)
	expectToolThenText(llm, "call_file", "send_file", `{"path":"inbox/1-notes.txt"}`, "Sending today's note.")
	app, bot := newTestApp(t, layout, 7, nil, llm)
	sent := make(chan struct{})
	bot.On("SendChatAction", mock.Anything, "upload_document").Return(nil).Once()
	bot.On("SendDocument", mock.Anything, mock.MatchedBy(func(path string) bool {
		return strings.HasSuffix(path, "1-notes.txt")
	})).Return(nil).Once().Run(func(mock.Arguments) { close(sent) })
	bot.On("SendReply", mock.Anything, textContaining("Sending today's note."), mock.Anything).Return(nil).Once()
	app.acceptUpdate(userUpdate(1, 7, "send me today's note"))
	waitForCall(t, sent)
}

func TestOldStateStillLoads(t *testing.T) {
	path := filepath.Join(t.TempDir(), "state.json")
	body := []byte(`{"offset":3,"threads":{"7":{"summary":"earlier","msgs":[{"role":"user","content":"hi"}]}}}`)
	if err := os.WriteFile(path, body, 0o600); err != nil {
		t.Fatal(err)
	}
	s, err := loadState(path)
	if err != nil {
		t.Fatal(err)
	}
	if s.Offset != 3 || s.Threads["7"].Msgs[0].Content != "hi" || s.Threads["7"].Pending != nil {
		t.Fatalf("state %+v", s)
	}
}

func TestCancelDropsUnconfirmedAction(t *testing.T) {
	layout := testLayout(t)
	started := make(chan struct{})
	llm := newMockLLM(t)
	llm.On("ChatCompletion", mock.Anything, requestWithRole("tool")).Run(func(args mock.Arguments) {
		close(started)
		ctx := args.Get(0).(context.Context)
		<-ctx.Done()
	}).Return(nil, context.Canceled).Once()
	llm.On("ChatCompletion", mock.Anything, mock.Anything).Return(toolResp("call_buy", "buy", `{"item":"tea"}`), nil).Once()
	reg := &Registry{}
	require.NoError(t, reg.Register(Tool{
		Name: "buy", Confirm: true, Parameters: optionalProps(),
		Handler: func(_ context.Context, _ map[string]any) (string, error) {
			require.FailNow(t, "confirmed action ran after cancel")
			return "", nil
		},
	}))
	app, bot := newTestApp(t, layout, 7, reg, llm)
	cancelled := make(chan struct{})
	bot.On("SendMessage", mock.Anything, textContaining("Cancelled.")).Return(nil).Once().Run(func(mock.Arguments) { close(cancelled) })
	app.acceptUpdate(userUpdate(1, 7, "buy tea"))
	<-started
	app.acceptUpdate(userUpdate(2, 7, "/cancel"))
	waitForCall(t, cancelled)
	loaded, err := loadState(layout.State)
	require.NoError(t, err)
	require.Nil(t, loaded.Threads["7"].Pending)
}

func TestInboundPhotoIsPartOfTheConversation(t *testing.T) {
	layout := testLayout(t)
	llm := newMockLLM(t)
	llm.On("ChatCompletion", mock.Anything, requestContaining("inbox/1-photo.jpg")).Return(textResp("got the photo"), nil).Once()
	app, bot := newTestApp(t, layout, 7, nil, llm)
	got := make(chan struct{})
	bot.On("DownloadFile", mock.Anything, "big", mock.Anything, mock.Anything).Return(nil).Once()
	bot.On("SendReply", mock.Anything, textContaining("got the photo"), mock.Anything).Return(nil).Once().Run(func(mock.Arguments) { close(got) })
	u := userUpdate(1, 7, "")
	u.Message.Photo = []PhotoSize{{FileID: "small", FileSize: 10}, {FileID: "big", FileSize: 20}}
	app.acceptUpdate(u)
	waitForCall(t, got)
	saved, err := os.ReadFile(filepath.Join(layout.Inbox, "1-photo.jpg"))
	require.NoError(t, err)
	require.Equal(t, "file-bytes", string(saved))
}

func TestDownloadFile(t *testing.T) {
	const token = "secret-token"
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Query().Get("file_id") == "bad" {
			_, _ = fmt.Fprintf(w, `{"ok":false,"description":"nope %s"}`, token)
			return
		}
		if strings.Contains(r.URL.Path, "/getFile") {
			_, _ = fmt.Fprint(w, `{"ok":true,"result":{"file_path":"documents/note.txt","file_size":4}}`)
			return
		}
		_, _ = w.Write([]byte("note"))
	}))
	t.Cleanup(srv.Close)

	bot := &TelegramBot{Token: token, BaseURL: srv.URL}
	dest := filepath.Join(t.TempDir(), "out")
	if err := bot.DownloadFile(context.Background(), "fid", dest, 100); err != nil {
		t.Fatal(err)
	}
	body, err := os.ReadFile(dest)
	if err != nil {
		t.Fatal(err)
	}
	if string(body) != "note" {
		t.Fatalf("body %q", body)
	}
	err = bot.DownloadFile(context.Background(), "bad", filepath.Join(t.TempDir(), "nope"), 100)
	if err == nil || strings.Contains(err.Error(), token) {
		t.Fatalf("error should hide the token, got %v", err)
	}
}

func TestInboundNameStripsPath(t *testing.T) {
	if got := inboundName(4, "../secret.txt"); got != "4-secret.txt" {
		t.Fatalf("got %s", got)
	}
}

func TestWorkspaceToolsListWriteEditAndProtectInternalFiles(t *testing.T) {
	layout := testLayout(t)
	ws := NewWorkspace(layout.Root)
	require.NoError(t, os.WriteFile(layout.PersonaMD, []byte("be brief & direct"), 0o600))
	require.NoError(t, os.WriteFile(layout.MemoryMD, []byte("## Housing & budget\n- \"buy milk\"\n"), 0o600))

	reg := &Registry{}
	require.NoError(t, registerBuiltinTools(reg, layout, ws))

	// System prompt loads raw PERSONA.md without XML escaping, and omits MEMORY.md.
	prompt := buildSystemPrompt(ChatThread{}, ws.LoadPersona())
	require.Contains(t, prompt, "--- PERSONA.md ---\nbe brief & direct")
	require.NotContains(t, prompt, "&amp;")
	require.NotContains(t, prompt, "buy milk")

	// Empty notes/ listing returns "(empty)" instead of erroring.
	got, err := reg.Call(context.Background(), "list_files", `{"dir":"notes"}`)
	require.NoError(t, err)
	require.Equal(t, "(empty)", got)

	// Write a note file under notes/ and verify list_files shows it.
	_, err = reg.Call(context.Background(), "write_file", `{"path":"notes/groceries.md","content":"# Groceries\n- milk\n"}`)
	require.NoError(t, err)
	got, err = reg.Call(context.Background(), "list_files", `{}`)
	require.NoError(t, err)
	require.Contains(t, got, "MEMORY.md")
	require.Contains(t, got, "PERSONA.md")
	require.Contains(t, got, "notes/groceries.md")
	require.NotContains(t, got, "state.json")

	// edit_file matches raw & and quotes verbatim, removes, and appends.
	_, err = reg.Call(context.Background(), "edit_file", `{"path":"MEMORY.md","old_text":"## Housing & budget\n- \"buy milk\"\n","new_text":"## Housing & budget\n- \"bought milk\"\n"}`)
	require.NoError(t, err)
	require.Equal(t, "## Housing & budget\n- \"bought milk\"\n", ws.LoadMemory())

	_, err = reg.Call(context.Background(), "edit_file", `{"path":"notes/groceries.md","old_text":"","new_text":"- eggs\n"}`)
	require.NoError(t, err)
	readOut, err := reg.Call(context.Background(), "read_file", `{"path":"notes/groceries.md"}`)
	require.NoError(t, err)
	require.Equal(t, "# Groceries\n- milk\n- eggs\n", readOut)

	// Missing, ambiguous, and empty edits fail cleanly without modifying the file.
	_, err = reg.Call(context.Background(), "edit_file", `{"path":"notes/groceries.md","old_text":"missing","new_text":"x"}`)
	require.Error(t, err)
	_, err = reg.Call(context.Background(), "edit_file", `{"path":"notes/groceries.md","old_text":"- ","new_text":"* "}`)
	require.Error(t, err)
	_, err = reg.Call(context.Background(), "edit_file", `{"path":"notes/groceries.md","old_text":"","new_text":""}`)
	require.Error(t, err)

	// Protected internal paths cannot be written or edited.
	for _, bad := range []string{"state.json", "HEARTBEAT.md", "inbox/a.txt", "../escape.md"} {
		_, err = reg.Call(context.Background(), "write_file", fmt.Sprintf(`{"path":%q,"content":"nope"}`, bad))
		require.Error(t, err, "write_file should refuse %s", bad)
		_, err = reg.Call(context.Background(), "edit_file", fmt.Sprintf(`{"path":%q,"old_text":"","new_text":"nope"}`, bad))
		require.Error(t, err, "edit_file should refuse %s", bad)
	}

	// EnsureDefaults never overwrites existing files.
	require.NoError(t, ws.EnsureDefaults())
	require.Equal(t, "be brief & direct", ws.LoadPersona())
	require.Equal(t, "## Housing & budget\n- \"bought milk\"\n", ws.LoadMemory())
}

func TestWrapUserMessageEscapes(t *testing.T) {
	out := wrapUserMessage(Msg{Sender: `a"b`, Content: "1 < 2", SenderID: 7}, "")
	if !strings.Contains(out, `sender="a&quot;b"`) || !strings.Contains(out, "1 &lt; 2") || !strings.HasSuffix(out, "</message>") {
		t.Fatal(out)
	}
	if strings.Contains(out, "<caption>") || strings.Contains(out, "<attachment") || strings.Contains(out, "<reply_to") {
		t.Fatal(out)
	}
}

func TestWrapAttachmentAndCaption(t *testing.T) {
	out := wrapUserMessage(Msg{
		Content:    "Can you see this",
		AttachRel:  "inbox/320-photo.jpg",
		AttachName: "320-photo.jpg",
		AttachMIME: "image/jpeg",
		AttachSize: 72545,
	}, "")
	if !strings.Contains(out, "<caption>Can you see this</caption>") {
		t.Fatal(out)
	}
	if !strings.Contains(out, `<attachment path="inbox/320-photo.jpg" name="320-photo.jpg" mime="image/jpeg" size="72545"/>`) {
		t.Fatal(out)
	}
	legacy := wrapUserMessage(Msg{Content: "Can you see this\n\nAttached file saved at inbox/320-photo.jpg."}, "")
	if !strings.Contains(legacy, "<caption>Can you see this</caption>") || !strings.Contains(legacy, `<attachment path="inbox/320-photo.jpg" name="320-photo.jpg"/>`) {
		t.Fatal(legacy)
	}
	if strings.Contains(legacy, "Attached file saved at") {
		t.Fatal(legacy)
	}
}

func TestToolTimeoutReportedToModel(t *testing.T) {
	old := toolExecTimeout
	toolExecTimeout = 20 * time.Millisecond
	t.Cleanup(func() { toolExecTimeout = old })

	llm := newMockLLM(t)
	expectToolThenText(llm, "call_slow", "slow", `{}`, "the tool timed out")
	reg := &Registry{}
	require.NoError(t, reg.Register(Tool{
		Name: "slow", Parameters: optionalProps(),
		Handler: func(ctx context.Context, _ map[string]any) (string, error) {
			<-ctx.Done()
			return "", ctx.Err()
		},
	}))
	_, reply, _, err := chatWithTools(context.Background(), llm, "m", ChatThread{Msgs: []Msg{{Role: "user", Content: "go"}}}, InboundEnvelope{Timestamp: time.Now()}, reg, "", "", "")
	require.NoError(t, err)
	require.Equal(t, "the tool timed out", reply)
	require.Contains(t, requestText(llm.request(1)), "timed out")
}

func tinyJPEG(t *testing.T) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, 1, 1))
	img.Set(0, 0, color.RGBA{R: 255, A: 255})
	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, img, nil); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func TestInboundPhotoIsShownToTheModel(t *testing.T) {
	layout := testLayout(t)
	llm := newMockLLM(t)
	llm.On("ChatCompletion", mock.Anything, mock.Anything).Return(textResp("got the photo"), nil).Once()
	app, bot := newTestApp(t, layout, 7, nil, llm)
	bot.payload = tinyJPEG(t)
	got := make(chan struct{})
	bot.On("DownloadFile", mock.Anything, "fit", mock.Anything, mock.Anything).Return(nil).Once()
	bot.On("SendReply", mock.Anything, textContaining("got the photo"), mock.Anything).Return(nil).Once().Run(func(mock.Arguments) { close(got) })
	u := userUpdate(1, 7, "what is this?")
	u.Message.Photo = []PhotoSize{
		{FileID: "small", FileSize: 100},
		{FileID: "huge", FileSize: maxImageBytes + 1},
		{FileID: "fit", FileSize: 4000},
	}
	app.acceptUpdate(u)
	waitForCall(t, got)

	req := llm.request(0)
	var user *openrouter.Message
	for i := range req.Messages {
		if req.Messages[i].Role == "user" {
			user = &req.Messages[i]
		}
	}
	require.NotNil(t, user)
	require.Len(t, user.Images, 1)
	require.True(t, strings.HasPrefix(user.Images[0].URL, "data:image/jpeg;base64,"))
	require.Contains(t, user.Content, "what is this?")
	require.Contains(t, user.Content, "inbox/1-photo.jpg")
	raw, err := json.Marshal(user)
	require.NoError(t, err)
	require.Contains(t, string(raw), `"image_url"`)
}

type hearingLLM struct {
	*mockLLM
	transcript string
	format     string
	audio      []byte
}

func (h *hearingLLM) Transcribe(_ context.Context, audio []byte, format string) (string, error) {
	h.format = format
	h.audio = append([]byte(nil), audio...)
	if h.transcript == "" {
		return "", fmt.Errorf("empty")
	}
	return h.transcript, nil
}

func TestVoiceNoteIsTranscribedIntoTheTurn(t *testing.T) {
	layout := testLayout(t)
	base := newMockLLM(t)
	base.On("ChatCompletion", mock.Anything, mock.Anything).Return(textResp("On it."), nil).Once()
	hear := &hearingLLM{mockLLM: base, transcript: "order coffee beans"}
	app, bot := newTestApp(t, layout, 7, nil, hear)
	bot.payload = []byte("OggS-voice")
	got := make(chan struct{})
	bot.On("SendChatAction", int64(7), "typing").Return(nil).Maybe()
	bot.On("DownloadFile", mock.Anything, "v1", mock.Anything, mock.Anything).Return(nil).Once()
	bot.On("SendReply", int64(7), "On it.", 1).Return(nil).Once().Run(func(mock.Arguments) { close(got) })

	u := userUpdate(1, 7, "")
	u.Message.Caption = "for Sam"
	u.Message.Voice = &Voice{FileID: "v1", MimeType: "audio/ogg", FileSize: 12}
	app.acceptUpdate(u)
	waitForCall(t, got)

	require.Equal(t, "ogg", hear.format)
	require.Equal(t, "OggS-voice", string(hear.audio))
	entries, err := os.ReadDir(layout.Inbox)
	require.NoError(t, err)
	require.Empty(t, entries)

	req := base.request(0)
	var user string
	for _, m := range req.Messages {
		if m.Role == "user" {
			user = m.Content
		}
	}
	require.Contains(t, user, "<voice>")
	require.Contains(t, user, "for Sam\norder coffee beans")
	require.Contains(t, user, "</voice>")

	thread := app.state.Threads["7"]
	require.NotEmpty(t, thread.Msgs)
	require.True(t, thread.Msgs[0].Voice)
	require.Equal(t, "for Sam\norder coffee beans", thread.Msgs[0].Content)
	require.Empty(t, thread.Msgs[0].AttachRel)
}

func TestVoiceNoteWithoutTranscriberIsRefused(t *testing.T) {
	layout := testLayout(t)
	llm := newMockLLM(t)
	app, bot := newTestApp(t, layout, 7, nil, llm)
	refused := make(chan struct{})
	bot.On("SendChatAction", int64(7), "typing").Return(nil).Maybe()
	bot.On("SendMessage", int64(7), "I couldn't hear that voice note.").Return(nil).Once().Run(func(mock.Arguments) { close(refused) })

	u := userUpdate(1, 7, "")
	u.Message.Voice = &Voice{FileID: "v1", FileSize: 12}
	app.acceptUpdate(u)
	waitForCall(t, refused)
	llm.AssertNotCalled(t, "ChatCompletion", mock.Anything, mock.Anything)
}

func TestOversizedImageDocumentIsRefused(t *testing.T) {
	layout := testLayout(t)
	llm := newMockLLM(t)
	app, bot := newTestApp(t, layout, 7, nil, llm)
	refused := make(chan struct{})
	bot.On("SendMessage", mock.Anything, textContaining("Send it as a photo instead of a file.")).Return(nil).Once().Run(func(mock.Arguments) { close(refused) })
	u := userUpdate(1, 7, "")
	u.Message.Document = &Document{FileID: "big", FileName: "scan.jpg", MimeType: "image/jpeg", FileSize: maxImageBytes + 1}
	app.acceptUpdate(u)
	waitForCall(t, refused)
	llm.AssertNumberOfCalls(t, "ChatCompletion", 0)
}

func TestOversizedPhotoIsRefused(t *testing.T) {
	layout := testLayout(t)
	llm := newMockLLM(t)
	app, bot := newTestApp(t, layout, 7, nil, llm)
	refused := make(chan struct{})
	bot.On("SendMessage", mock.Anything, textContaining("That photo is too large for me to view.")).Return(nil).Once().Run(func(mock.Arguments) { close(refused) })
	u := userUpdate(1, 7, "look")
	u.Message.Photo = []PhotoSize{{FileID: "big", FileSize: maxImageBytes + 1}}
	app.acceptUpdate(u)
	waitForCall(t, refused)
	llm.AssertNumberOfCalls(t, "ChatCompletion", 0)
}

func TestSavedPhotoPathIsShownWithoutImageRel(t *testing.T) {
	root := t.TempDir()
	inbox := filepath.Join(root, "inbox")
	if err := os.MkdirAll(inbox, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(inbox, "320-photo.jpg"), tinyJPEG(t), 0o600); err != nil {
		t.Fatal(err)
	}
	msgs := []Msg{{
		Role:    "user",
		Content: "Can you see this\n\nAttached file saved at inbox/320-photo.jpg.",
	}}
	out := msgsToOpenRouter(msgs, root, 0, len(msgs))
	if len(out[0].Images) != 1 || !strings.HasPrefix(out[0].Images[0].URL, "data:image/jpeg;base64,") {
		t.Fatalf("saved photo was not attached: %+v", out[0].Images)
	}
}

func TestOldImageIsNotResent(t *testing.T) {
	root := t.TempDir()
	inbox := filepath.Join(root, "inbox")
	if err := os.MkdirAll(inbox, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(inbox, "1-photo.jpg"), tinyJPEG(t), 0o600); err != nil {
		t.Fatal(err)
	}
	msgs := make([]Msg, imageAttachWindow+1)
	msgs[0] = Msg{Role: "user", Content: "see this", ImageRel: "inbox/1-photo.jpg"}
	for i := 1; i < len(msgs); i++ {
		msgs[i] = Msg{Role: "user", Content: fmt.Sprintf("later %d", i)}
	}
	out := msgsToOpenRouter(msgs, root, len(msgs)-imageAttachWindow, len(msgs))
	if len(out[0].Images) != 0 {
		t.Fatal("old image was attached")
	}
	if !strings.Contains(out[0].Content, "see this") {
		t.Fatal(out[0].Content)
	}
	recent := msgsToOpenRouter(msgs[:1], root, 0, len(msgs))
	if len(recent[0].Images) != 1 {
		t.Fatal("recent image was not attached")
	}
}

func TestImageStaysThroughToolRound(t *testing.T) {
	layout := testLayout(t)
	if err := os.WriteFile(filepath.Join(layout.Inbox, "1-photo.jpg"), tinyJPEG(t), 0o600); err != nil {
		t.Fatal(err)
	}
	llm := newMockLLM(t)
	expectToolThenText(llm, "call_x", "echo", `{}`, "described")
	reg := &Registry{}
	require.NoError(t, reg.Register(Tool{
		Name: "echo", Parameters: optionalProps(),
		Handler: func(_ context.Context, _ map[string]any) (string, error) {
			return "ok", nil
		},
	}))
	thread := ChatThread{Msgs: []Msg{{Role: "user", Content: "what is this?", ImageRel: "inbox/1-photo.jpg"}}}
	_, reply, _, err := chatWithTools(context.Background(), llm, "m", thread, InboundEnvelope{Timestamp: time.Now()}, reg, "", "", layout.Root)
	require.NoError(t, err)
	require.Equal(t, "described", reply)
	llm.AssertNumberOfCalls(t, "ChatCompletion", 2)
	var found bool
	for _, m := range llm.request(1).Messages {
		if m.Role == "user" && len(m.Images) == 1 {
			found = true
		}
	}
	require.True(t, found, "image dropped during the tool round")
}

func TestReadFileTextAndBinary(t *testing.T) {
	root := t.TempDir()
	if err := os.WriteFile(filepath.Join(root, "note.txt"), []byte("hello"), 0o600); err != nil {
		t.Fatal(err)
	}
	big := bytes.Repeat([]byte("a"), maxReadTextBytes+10)
	if err := os.WriteFile(filepath.Join(root, "big.txt"), big, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "blob.bin"), []byte{0, 1, 2, 3}, 0o600); err != nil {
		t.Fatal(err)
	}
	reg := &Registry{}
	if err := registerReadFile(reg, root); err != nil {
		t.Fatal(err)
	}
	got, err := reg.Call(context.Background(), "read_file", `{"path":"note.txt"}`)
	if err != nil || got != "hello" {
		t.Fatalf("text %q %v", got, err)
	}
	got, err = reg.Call(context.Background(), "read_file", `{"path":"big.txt"}`)
	if err != nil || !strings.Contains(got, "truncated") || len(got) > maxToolResultChars {
		t.Fatalf("truncated %d %q %v", len(got), got[len(got)-40:], err)
	}
	got, err = reg.Call(context.Background(), "read_file", `{"path":"blob.bin"}`)
	if err != nil || !strings.Contains(got, "not text") {
		t.Fatalf("binary %q %v", got, err)
	}
	if _, err := reg.Call(context.Background(), "read_file", `{"path":"../note.txt"}`); err == nil {
		t.Fatal("accepted a path outside the data directory")
	}
}

func TestReadFileImageIsAttachedOnTheNextRequest(t *testing.T) {
	layout := testLayout(t)
	if err := os.WriteFile(filepath.Join(layout.Inbox, "1-photo.jpg"), tinyJPEG(t), 0o600); err != nil {
		t.Fatal(err)
	}
	reg := &Registry{}
	if err := registerReadFile(reg, layout.Root); err != nil {
		t.Fatal(err)
	}
	llm := newMockLLM(t)
	expectToolThenText(llm, "call_read", "read_file", `{"path":"inbox/1-photo.jpg"}`, "a red pixel")
	thread := ChatThread{Msgs: []Msg{{Role: "user", Content: "what is in the photo?"}}}
	_, reply, _, err := chatWithTools(context.Background(), llm, "m", thread, InboundEnvelope{Timestamp: time.Now()}, reg, "", "", layout.Root)
	require.NoError(t, err)
	require.Equal(t, "a red pixel", reply)
	req := llm.request(1)
	var tool *openrouter.Message
	for i := range req.Messages {
		if req.Messages[i].Role == "tool" {
			tool = &req.Messages[i]
		}
	}
	require.NotNil(t, tool)
	require.Len(t, tool.Images, 1)
	require.True(t, strings.HasPrefix(tool.Images[0].URL, "data:image/jpeg;base64,"))
	require.NotContains(t, tool.Content, "base64,")
}

func TestPDFIsAttachedOnlyOnTheCurrentTurn(t *testing.T) {
	root := t.TempDir()
	inbox := filepath.Join(root, "inbox")
	if err := os.MkdirAll(inbox, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(inbox, "a.pdf"), []byte("%PDF-1.1\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	msgs := []Msg{{
		Role:       "tool",
		Content:    "PDF inbox/a.pdf is attached.",
		AttachRel:  "inbox/a.pdf",
		AttachMIME: "application/pdf",
	}, {Role: "user", Content: "later"}}
	old := msgsToOpenRouter(msgs, root, 0, len(msgs))
	if len(old[0].Files) != 0 {
		t.Fatal("old PDF was attached again")
	}
	fresh := msgsToOpenRouter(msgs, root, 0, 0)
	if len(fresh[0].Files) != 1 || !strings.HasPrefix(fresh[0].Files[0].DataURL, "data:application/pdf;base64,") {
		t.Fatalf("current PDF missing: %+v", fresh[0].Files)
	}
}

func TestRequestEnablesReasoningAndWebTools(t *testing.T) {
	llm := newMockLLM(t)
	llm.On("ChatCompletion", mock.Anything, mock.Anything).Return(textResp("ok"), nil).Once()
	thread := ChatThread{Msgs: []Msg{{Role: "user", Content: "what time does it open"}}}
	_, reply, _, err := chatWithTools(context.Background(), llm, "m", thread, InboundEnvelope{Timestamp: time.Now()}, &Registry{}, "", "", "")
	require.NoError(t, err)
	require.Equal(t, "ok", reply)
	req := llm.request(0)
	if req.Reasoning == nil || !req.Reasoning.Enabled || req.Reasoning.Effort != "high" {
		t.Fatalf("reasoning configuration: %+v", req.Reasoning)
	}
	if req.MaxToolCalls == nil || *req.MaxToolCalls != 5 {
		t.Fatalf("tool budget %+v", req.MaxToolCalls)
	}
	var search, fetch bool
	for _, tool := range req.Tools {
		switch tool.Type {
		case "openrouter:web_search":
			search = true
			if tool.Parameters["max_uses"] != 3 || tool.Parameters["max_results"] != 5 {
				t.Fatalf("search parameters %+v", tool.Parameters)
			}
		case "openrouter:web_fetch":
			fetch = true
			if tool.Parameters["max_uses"] != 2 {
				t.Fatalf("fetch parameters %+v", tool.Parameters)
			}
		}
	}
	if !search || !fetch {
		t.Fatalf("server tools missing: %+v", req.Tools)
	}
}

func TestReasoningIsPassedThroughAToolRoundAndNotSaved(t *testing.T) {
	llm := newMockLLM(t)
	resp := toolResp("call_1", "echo", `{}`)
	resp.Choices[0].Message.Reasoning = "keep this thought"
	resp.Choices[0].Message.ReasoningDetails = json.RawMessage(`[{"type":"reasoning.text"}]`)
	llm.On("ChatCompletion", mock.Anything, requestWithRole("tool")).Return(textResp("done"), nil).Once()
	llm.On("ChatCompletion", mock.Anything, mock.Anything).Return(resp, nil).Once()
	reg := &Registry{}
	require.NoError(t, reg.Register(Tool{
		Name: "echo", Parameters: optionalProps(),
		Handler: func(_ context.Context, _ map[string]any) (string, error) {
			return "hi", nil
		},
	}))
	thread := ChatThread{Msgs: []Msg{{Role: "user", Content: "go"}}}
	msgs, reply, _, err := chatWithTools(context.Background(), llm, "m", thread, InboundEnvelope{Timestamp: time.Now()}, reg, "", "", "")
	require.NoError(t, err)
	require.Equal(t, "done", reply)
	var saw bool
	for _, m := range llm.request(1).Messages {
		if m.Role == "assistant" && m.Reasoning == "keep this thought" && string(m.ReasoningDetails) == `[{"type":"reasoning.text"}]` {
			saw = true
		}
	}
	require.True(t, saw, "reasoning was not sent back with the tool result")
	raw, err := json.Marshal(msgs)
	require.NoError(t, err)
	require.NotContains(t, string(raw), "keep this thought")
	require.NotContains(t, string(raw), "reasoning")
}

func TestServerToolCallIsNotRunLocally(t *testing.T) {
	llm := newMockLLM(t)
	resp := toolResp("call_web", "openrouter:web_search", `{"query":"hours"}`)
	resp.Choices[0].Message.Content = "It opens at 9."
	resp.Choices[0].Message.ToolCalls[0].Type = "openrouter:web_search"
	llm.On("ChatCompletion", mock.Anything, mock.Anything).Return(resp, nil).Once()
	_, reply, _, err := chatWithTools(context.Background(), llm, "m", ChatThread{Msgs: []Msg{{Role: "user", Content: "hours?"}}}, InboundEnvelope{Timestamp: time.Now()}, &Registry{}, "", "", "")
	require.NoError(t, err)
	require.Equal(t, "It opens at 9.", reply)
	llm.AssertNumberOfCalls(t, "ChatCompletion", 1)
}

func TestReplyIsQuotedInTheSameThread(t *testing.T) {
	llm := newMockLLM(t)
	llm.On("ChatCompletion", mock.Anything, requestContaining("<reply_to")).Return(textResp("Five works."), nil).Once()
	app, bot := newTestApp(t, testLayout(t), 7, nil, llm)
	sent := make(chan struct{})
	bot.On("SendReply", mock.Anything, textContaining("Five works."), 10).Return(nil).Once().Run(func(mock.Arguments) { close(sent) })
	u := userUpdate(10, 7, "Can we leave at five?")
	u.Message.ReplyToMessage = &Message{
		MessageID: 3,
		Text:      "Flight leaves at 7:10.",
		From:      &User{ID: 8, Username: "alex"},
	}
	app.acceptUpdate(u)
	waitForCall(t, sent)
	saw := requestText(llm.request(0))
	require.Contains(t, saw, `<reply_to message_id="3" sender="alex">Flight leaves at 7:10.</reply_to>`)
	require.Contains(t, saw, "Can we leave at five?")
}

func TestReplyQuoteIsEscapedAndCapped(t *testing.T) {
	parent := strings.Repeat("a", replyQuoteRunes+20) + " <tag>"
	msg := userMessage(&Message{
		MessageID: 4,
		Text:      "ok",
		Date:      time.Now().Unix(),
		Chat:      Chat{ID: 7},
		From:      &User{Username: "preetam"},
		ReplyToMessage: &Message{
			MessageID: 2,
			Text:      `say "hi" ` + parent,
			From:      &User{Username: `a"b`},
		},
	}, "ok", savedFile{})
	if msg.ReplyToID != 2 || msg.ReplyToSender != `a"b` {
		t.Fatalf("%+v", msg)
	}
	if strings.Contains(msg.ReplyToText, "<tag>") || !strings.HasSuffix(msg.ReplyToText, "…") {
		t.Fatalf("quote %q", msg.ReplyToText)
	}
	out := wrapUserMessage(msg, "")
	if !strings.Contains(out, `sender="a&quot;b"`) || strings.Contains(out, "<tag>") {
		t.Fatal(out)
	}
}

func TestUserMessageTimestampInLocalTimezone(t *testing.T) {
	// 2026-09-28 06:13:25 UTC is 2026-09-27 23:13:25 PDT (-07:00).
	unix := int64(1790576005)
	msg := userMessage(&Message{
		MessageID: 10,
		Text:      "hello",
		Date:      unix,
		Chat:      Chat{ID: 123},
		From:      &User{ID: 456, Username: "preetam"},
	}, "hello", savedFile{})

	loc := loadTimezone()
	expected := time.Unix(unix, 0).In(loc).Format(time.RFC3339)
	require.Equal(t, expected, msg.Time)
	require.Contains(t, msg.Time, "-07:00")
}

func TestSendReplyFallsBackWhenTargetIsGone(t *testing.T) {
	var sawReply []bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		_, replied := body["reply_parameters"]
		sawReply = append(sawReply, replied)
		if replied {
			_, _ = fmt.Fprint(w, `{"ok":false,"description":"Bad Request: message to be replied not found"}`)
			return
		}
		_, _ = fmt.Fprint(w, `{"ok":true}`)
	}))
	t.Cleanup(srv.Close)
	bot := &TelegramBot{Token: "token", BaseURL: srv.URL}
	if err := bot.SendReply(1, "Five works.", 10); err != nil {
		t.Fatal(err)
	}
	if len(sawReply) != 2 || !sawReply[0] || sawReply[1] {
		t.Fatalf("reply attempts %v", sawReply)
	}
}

func TestIsNoResponse(t *testing.T) {
	require.True(t, isNoResponse(""))
	require.True(t, isNoResponse("   "))
	require.True(t, isNoResponse("[[no response]]"))
	require.True(t, isNoResponse("[[No Response]]"))
	require.True(t, isNoResponse("[[NO RESPONSE]]"))
	require.True(t, isNoResponse("  [[no response]]  \n"))
	require.True(t, isNoResponse("`[[no response]]`"))
	require.True(t, isNoResponse(`"[[no response]]"`))
	require.True(t, isNoResponse("[no response]"))
	require.True(t, isNoResponse("[[no-response]]"))
	require.True(t, isNoResponse("[[no response]] nothing to report"))
	require.True(t, isNoResponse("checked items: [[no response]]"))

	require.False(t, isNoResponse("Hello world"))
	require.False(t, isNoResponse("No response needed from you, but here is an update."))
}

func TestHeartbeatHourSchedule(t *testing.T) {
	require.False(t, isHeartbeatSlot(7, 0))
	require.False(t, isHeartbeatSlot(7, 29))
	require.True(t, isHeartbeatSlot(7, 30))
	require.True(t, isHeartbeatSlot(7, 45))
	require.False(t, isHeartbeatSlot(9, 0))
	require.True(t, isHeartbeatSlot(12, 0))
	require.True(t, isHeartbeatSlot(15, 0))
	require.False(t, isHeartbeatSlot(18, 0))
	require.False(t, isHeartbeatSlot(19, 15))
	require.True(t, isHeartbeatSlot(19, 30))
	require.True(t, isHeartbeatSlot(23, 0))
	require.True(t, isHeartbeatSlot(23, 29))
	require.False(t, isHeartbeatSlot(23, 30))
	require.False(t, isNightlyTidySlot(23, 0))
	require.False(t, isNightlyTidySlot(23, 30))
	require.False(t, isNightlyTidySlot(2, 29))
	require.True(t, isNightlyTidySlot(2, 30))
}

func TestHeartbeatSuppressesTelegramOnNoResponse(t *testing.T) {
	layout := testLayout(t)
	require.NoError(t, ensureHeartbeatMarkdown(layout.HeartbeatMD))

	llm := newMockLLM(t)
	expectText(llm, "[[no response]]")

	app, bot := newTestApp(t, layout, 12345, nil, llm)

	loc := loadTimezone()
	ptTime := time.Date(2026, time.September, 27, 7, 30, 0, 0, loc)

	app.checkHeartbeatAt(ptTime)
	app.wg.Wait()

	bot.AssertNotCalled(t, "SendMessage", mock.Anything, mock.Anything)
	bot.AssertNotCalled(t, "SendReply", mock.Anything, mock.Anything, mock.Anything)

	require.Equal(t, ptTime.Unix(), app.state.LastHeartbeatAt)

	thread := app.state.Threads["12345"]
	require.Empty(t, thread.Msgs)
}

func TestHeartbeatDeliversProactiveMessage(t *testing.T) {
	layout := testLayout(t)
	require.NoError(t, ensureHeartbeatMarkdown(layout.HeartbeatMD))

	llm := newMockLLM(t)
	expectText(llm, "Good morning. Reminder: 10am design sync today.")

	app, bot := newTestApp(t, layout, 12345, nil, llm)

	bot.On("SendMessage", int64(12345), "Good morning. Reminder: 10am design sync today.").Return(nil).Once()

	loc := loadTimezone()
	ptTime := time.Date(2026, time.September, 27, 7, 30, 0, 0, loc)

	app.checkHeartbeatAt(ptTime)
	app.wg.Wait()

	bot.AssertExpectations(t)
	require.Equal(t, ptTime.Unix(), app.state.LastHeartbeatAt)

	thread := app.state.Threads["12345"]
	require.Len(t, thread.Msgs, 2)
	require.Equal(t, "user", thread.Msgs[0].Role)
	require.Contains(t, thread.Msgs[0].Content, "[Heartbeat check-in]")
	require.NotContains(t, thread.Msgs[0].Content, "<heartbeat>")
	require.Equal(t, "assistant", thread.Msgs[1].Role)
	require.Equal(t, "Good morning. Reminder: 10am design sync today.", thread.Msgs[1].Content)
}

func TestHeartbeatContextInjected(t *testing.T) {
	layout := testLayout(t)
	require.NoError(t, os.WriteFile(layout.PersonaMD, []byte("Role: Chief of Staff test instructions."), 0600))
	require.NoError(t, os.WriteFile(layout.MemoryMD, []byte("Open: quarterly review."), 0600))
	require.NoError(t, os.WriteFile(layout.HeartbeatMD, []byte("Check open deliverables."), 0600))

	llm := newMockLLM(t)
	expectText(llm, "[[no response]]")

	app, _ := newTestApp(t, layout, 12345, nil, llm)

	loc := loadTimezone()
	ptTime := time.Date(2026, time.September, 27, 12, 0, 0, 0, loc)

	app.checkHeartbeatAt(ptTime)
	app.wg.Wait()

	req := llm.request(0)
	require.NotEmpty(t, req.Messages)

	require.Equal(t, "system", req.Messages[0].Role)
	require.Contains(t, req.Messages[0].Content, "Role: Chief of Staff test instructions.")
	require.NotContains(t, req.Messages[0].Content, "Open: quarterly review.")
	require.NotContains(t, req.Messages[0].Content, "--- MEMORY.md")

	mem := req.Messages[len(req.Messages)-2]
	require.Equal(t, "user", mem.Role)
	require.Contains(t, mem.Content, "--- MEMORY.md (working memory, not a person speaking) ---\nOpen: quarterly review.")
	require.NotContains(t, mem.Content, "<message")

	lastMsg := req.Messages[len(req.Messages)-1]
	require.Equal(t, "user", lastMsg.Role)
	require.Contains(t, lastMsg.Content, "Check open deliverables.")
	require.Contains(t, lastMsg.Content, "12:00")
}

func TestHeartbeatDedupWithinSlot(t *testing.T) {
	layout := testLayout(t)
	require.NoError(t, ensureHeartbeatMarkdown(layout.HeartbeatMD))

	llm := newMockLLM(t)
	expectText(llm, "[[no response]]")

	app, _ := newTestApp(t, layout, 12345, nil, llm)

	loc := loadTimezone()
	ptTime := time.Date(2026, time.September, 27, 7, 30, 0, 0, loc)

	app.checkHeartbeatAt(ptTime)
	app.wg.Wait()
	llm.AssertNumberOfCalls(t, "ChatCompletion", 1)

	ptTime2 := time.Date(2026, time.September, 27, 7, 35, 0, 0, loc)
	app.checkHeartbeatAt(ptTime2)
	app.wg.Wait()
	llm.AssertNumberOfCalls(t, "ChatCompletion", 1)

	ptTime3 := time.Date(2026, time.September, 27, 8, 30, 0, 0, loc)
	app.checkHeartbeatAt(ptTime3)
	app.wg.Wait()
	llm.AssertNumberOfCalls(t, "ChatCompletion", 1)
}

func TestElevenPMHeartbeatFollowsEvening(t *testing.T) {
	layout := testLayout(t)
	require.NoError(t, ensureHeartbeatMarkdown(layout.HeartbeatMD))

	llm := newMockLLM(t)
	expectText(llm, "[[no response]]")
	expectText(llm, "[[no response]]")

	app, _ := newTestApp(t, layout, 12345, nil, llm)
	loc := loadTimezone()
	evening := time.Date(2026, time.September, 27, 19, 30, 0, 0, loc)
	night := time.Date(2026, time.September, 27, 23, 0, 0, 0, loc)

	app.checkHeartbeatAt(evening)
	app.wg.Wait()
	app.checkHeartbeatAt(night)
	app.wg.Wait()
	llm.AssertNumberOfCalls(t, "ChatCompletion", 2)

	app.checkHeartbeatAt(night.Add(10 * time.Minute))
	app.wg.Wait()
	llm.AssertNumberOfCalls(t, "ChatCompletion", 2)
}

func TestNightlyTidyEditsMemorySilentlyAndBacksUp(t *testing.T) {
	layout := testLayout(t)
	require.NoError(t, os.WriteFile(layout.PersonaMD, []byte("Role: Chief of Staff\n"), 0o600))
	require.NoError(t, os.WriteFile(layout.MemoryMD, []byte("Open: send menu\n"), 0o600))

	llm := newMockLLM(t)
	expectToolThenText(llm, "c1", "edit_file", `{"path":"MEMORY.md","old_text":"Open: send menu\n","new_text":"Sent menu last week\n"}`, "[[no response]]")

	app, bot := newTestApp(t, layout, 12345, nil, llm)
	app.state.Threads["99"] = ChatThread{Msgs: []Msg{{Role: "user", Content: "private mile time"}}}
	loc := loadTimezone()
	night := time.Date(2026, time.October, 15, 2, 30, 0, 0, loc)

	app.checkHeartbeatAt(night)
	app.wg.Wait()

	bot.AssertNotCalled(t, "SendMessage", mock.Anything, mock.Anything)
	bot.AssertNotCalled(t, "SendReply", mock.Anything, mock.Anything, mock.Anything)
	require.Equal(t, "Sent menu last week\n", app.workspace.LoadMemory())
	require.Empty(t, app.state.Threads["12345"].Msgs)
	req := llm.request(0)
	require.NotNil(t, req.Reasoning)
	require.Equal(t, "max", req.Reasoning.Effort)
	require.Contains(t, requestText(req), "private mile time")

	// Pre-tidy backups exist with the original content.
	memBak, err := os.ReadFile(filepath.Join(layout.MemoryBackups, "MEMORY-2026-10-15.md"))
	require.NoError(t, err)
	require.Equal(t, "Open: send menu\n", string(memBak))
	perBak, err := os.ReadFile(filepath.Join(layout.PersonaBackups, "PERSONA-2026-10-15.md"))
	require.NoError(t, err)
	require.Equal(t, "Role: Chief of Staff\n", string(perBak))

	// A second tick that night does not run again.
	app.checkHeartbeatAt(night.Add(5 * time.Minute))
	app.wg.Wait()
	llm.AssertNumberOfCalls(t, "ChatCompletion", 2)
}

func TestHeartbeatUsesMaxReasoningAndYieldsToLiveMessage(t *testing.T) {
	layout := testLayout(t)
	require.NoError(t, ensureHeartbeatMarkdown(layout.HeartbeatMD))

	started := make(chan struct{})
	llm := newMockLLM(t)
	llm.On("ChatCompletion", mock.Anything, requestContaining("[Heartbeat check-in]")).
		Run(func(args mock.Arguments) {
			close(started)
			<-args.Get(0).(context.Context).Done()
		}).
		Return(nil, context.Canceled).Once()
	llm.On("ChatCompletion", mock.Anything, requestContaining("live message")).
		Return(textResp("Live reply."), nil).Once()

	app, bot := newTestApp(t, layout, 12345, nil, llm)
	bot.On("SendChatAction", int64(12345), "typing").Return(nil).Maybe()
	bot.On("SendReply", int64(12345), "Live reply.", 1).Return(nil).Once()

	loc := loadTimezone()
	morning := time.Date(2026, time.December, 4, 7, 30, 0, 0, loc)
	app.checkHeartbeatAt(morning)
	waitForCall(t, started)

	// A live user message cancels the in-flight scheduled heartbeat and runs immediately.
	app.acceptUpdate(userUpdate(1, 12345, "live message"))
	app.wg.Wait()

	bot.AssertExpectations(t)
	require.Equal(t, 2, llm.calls())
	require.Equal(t, "max", llm.request(0).Reasoning.Effort)
	require.Equal(t, "high", llm.request(1).Reasoning.Effort)

	thread := app.state.Threads["12345"]
	require.Len(t, thread.Msgs, 2)
	require.Equal(t, "live message", thread.Msgs[0].Content)
	require.Equal(t, "Live reply.", thread.Msgs[1].Content)
}

func TestDigestThreadsExcludesUnansweredHeartbeats(t *testing.T) {
	loc := loadTimezone()
	hb1 := buildHeartbeatTranscriptMarker(time.Date(2026, time.December, 1, 7, 30, 0, 0, loc))
	hb2 := buildHeartbeatTranscriptMarker(time.Date(2026, time.December, 3, 7, 30, 0, 0, loc))
	hb3 := buildHeartbeatTranscriptMarker(time.Date(2026, time.December, 4, 7, 30, 0, 0, loc))

	threads := map[string]ChatThread{
		"-100": {Msgs: []Msg{
			{Role: "user", Sender: "system", Content: hb1},
			{Role: "assistant", Content: "Call Omni before noon"},
			{Role: "user", Sender: "Preetam", SenderID: 1, Content: "skipped it"},
			{Role: "assistant", Content: "Noted."},
			{Role: "user", Sender: "system", Content: hb2},
			{Role: "assistant", Content: "Ped line closes at 5"},
			{Role: "user", Sender: "system", Content: hb3},
			{Role: "assistant", Content: "Kindercare closures"},
		}},
		"-200": {Msgs: []Msg{
			{Role: "user", Sender: "system", Content: hb3},
			{Role: "assistant", Content: "Unanswered monologue"},
		}},
		"869": {Msgs: []Msg{
			{Role: "user", Sender: "Preetam", SenderID: 1, Content: "ran 1 mile"},
			{Role: "assistant", Content: "Logged."},
		}},
	}

	got := digestThreads(threads)
	require.Contains(t, got, "Call Omni before noon")
	require.Contains(t, got, "skipped it")
	require.Contains(t, got, "ran 1 mile")
	require.NotContains(t, got, "Ped line closes at 5")
	require.NotContains(t, got, "Kindercare closures")
	require.NotContains(t, got, "Unanswered monologue")
	require.NotContains(t, got, "Chat -200")
}

func TestPromptsEnforceMemoryProvenanceAndNoDeadlineLoophole(t *testing.T) {
	sys := buildSystemPrompt(ChatThread{}, "Be concise & sharp.")
	require.Contains(t, sys, "Provenance rule:")
	require.Contains(t, sys, "Never write hypothetical plans")
	require.Contains(t, sys, "without stapling unrelated calendar")
	require.Contains(t, sys, "Be concise & sharp.")
	require.NotContains(t, sys, "&amp;")

	hb := buildHeartbeatPrompt(time.Date(2026, time.December, 11, 7, 30, 0, 0, loadTimezone()), defaultHeartbeatMarkdown)
	require.Contains(t, hb, "never invent trips")
	require.Contains(t, hb, "even as the date approaches")
	require.NotContains(t, defaultHeartbeatMarkdown, "time-critical deadline arrives")

	tidy := buildNightlyTidyPrompt(time.Date(2026, time.December, 11, 2, 30, 0, 0, loadTimezone()))
	require.Contains(t, tidy, "Audit for provenance")
	require.Contains(t, tidy, "Never invent new calendar entries")
}

func TestDueReminderFiresOnTimeAndCleansUp(t *testing.T) {
	layout := testLayout(t)
	line := "- 2026-12-13 09:00 | @Alex | Bring screwdriver [Preetam, Dec 11]\n"
	require.NoError(t, os.WriteFile(layout.RemindersMD, []byte("# Reminders\n"+line), 0o600))

	loc := loadTimezone()
	before := time.Date(2026, time.December, 13, 8, 59, 0, 0, loc)
	atDue := time.Date(2026, time.December, 13, 9, 0, 0, 0, loc)

	require.False(t, hasDueReminder(layout.RemindersMD, before))
	require.True(t, hasDueReminder(layout.RemindersMD, atDue))

	llm := newMockLLM(t)
	expectToolThenText(llm, "c1", "edit_file", `{"path":"notes/reminders.md","old_text":"- 2026-12-13 09:00 | @Alex | Bring screwdriver [Preetam, Dec 11]\n","new_text":""}`, "[[Alex|1000000001]] Bring the screwdriver today.")

	app, bot := newTestApp(t, layout, 12345, nil, llm)
	bot.On("SendMessage", int64(12345), "[[Alex|1000000001]] Bring the screwdriver today.").Return(nil).Once()

	// Not due at 08:59 -> no call.
	app.checkHeartbeatAt(before)
	app.wg.Wait()
	llm.AssertNumberOfCalls(t, "ChatCompletion", 0)

	// Due at 09:00 -> fires outside heartbeat slots and cleans up notes/reminders.md.
	app.checkHeartbeatAt(atDue)
	app.wg.Wait()
	bot.AssertExpectations(t)
	require.False(t, hasDueReminder(layout.RemindersMD, atDue.Add(time.Minute)))
	raw, err := os.ReadFile(layout.RemindersMD)
	require.NoError(t, err)
	require.Equal(t, "# Reminders\n", string(raw))
}

func TestMemoryCommandRunsDeepPassWithoutBlockingChat(t *testing.T) {
	layout := testLayout(t)
	require.NoError(t, os.WriteFile(layout.MemoryMD, []byte("Open: send menu\n"), 0o600))
	llm := newMockLLM(t)
	expectToolThenText(llm, "c1", "edit_file", `{"path":"MEMORY.md","old_text":"Open: send menu\n","new_text":"Sent menu last week\n"}`, "[[no response]]")
	expectText(llm, "Noted.")

	app, bot := newTestApp(t, layout, 7, nil, llm)
	bot.On("SendChatAction", int64(7), "typing").Return(nil).Maybe()
	started := make(chan struct{})
	bot.On("SendMessage", int64(7), "Updating memory.").Return(nil).Once().Run(func(mock.Arguments) { close(started) })
	bot.On("SendReply", int64(7), "Noted.", 2).Return(nil).Once()

	app.acceptUpdate(userUpdate(1, 7, "/memory"))
	waitForCall(t, started)
	app.wg.Wait()
	require.Equal(t, "max", llm.request(0).Reasoning.Effort)
	require.Equal(t, "Sent menu last week\n", app.workspace.LoadMemory())
	require.Empty(t, app.state.Threads["7"].Msgs)

	app.acceptUpdate(userUpdate(2, 7, "still here"))
	app.wg.Wait()
	require.Len(t, app.state.Threads["7"].Msgs, 2)
}

func TestManualHeartbeatSilent(t *testing.T) {
	layout := testLayout(t)
	require.NoError(t, ensureHeartbeatMarkdown(layout.HeartbeatMD))

	llm := newMockLLM(t)
	expectText(llm, "[[no response]]")

	app, bot := newTestApp(t, layout, 12345, nil, llm)
	bot.On("SendChatAction", int64(12345), "typing").Return(nil).Maybe()

	app.acceptUpdate(userUpdate(1, 12345, "/heartbeat"))
	app.wg.Wait()

	bot.AssertNotCalled(t, "SendMessage", mock.Anything, mock.Anything)
	bot.AssertNotCalled(t, "SendReply", mock.Anything, mock.Anything, mock.Anything)
	require.Positive(t, app.state.LastHeartbeatAt)

	thread := app.state.Threads["12345"]
	require.Empty(t, thread.Msgs)
}

func TestManualHeartbeatMessage(t *testing.T) {
	layout := testLayout(t)
	require.NoError(t, ensureHeartbeatMarkdown(layout.HeartbeatMD))

	llm := newMockLLM(t)
	expectText(llm, "All systems nominal.")

	app, bot := newTestApp(t, layout, 12345, nil, llm)
	bot.On("SendChatAction", int64(12345), "typing").Return(nil).Maybe()
	bot.On("SendMessage", int64(12345), "All systems nominal.").Return(nil).Once()

	app.acceptUpdate(userUpdate(1, 12345, "/heartbeat"))
	app.wg.Wait()

	bot.AssertExpectations(t)
	require.Positive(t, app.state.LastHeartbeatAt)

	thread := app.state.Threads["12345"]
	require.Len(t, thread.Msgs, 2)
	require.Equal(t, "user", thread.Msgs[0].Role)
	require.Contains(t, thread.Msgs[0].Content, "[Heartbeat check-in]")
	require.Equal(t, "assistant", thread.Msgs[1].Role)
	require.Equal(t, "All systems nominal.", thread.Msgs[1].Content)
}

func TestSystemPromptHasNoClockAndKeepsStablePrefix(t *testing.T) {
	persona := "Role: Chief of Staff."
	base := buildSystemPrompt(ChatThread{}, persona)
	require.NotContains(t, base, "Current date and time")
	require.Contains(t, base, "--- PERSONA.md ---\n"+persona)
	require.NotContains(t, base, "--- MEMORY.md")

	// A summary is appended after the stable text, so it cannot break the cached prefix.
	withSummary := buildSystemPrompt(ChatThread{Summary: "earlier talk"}, persona)
	require.True(t, strings.HasPrefix(withSummary, base), "summary must only be appended")
	require.Contains(t, withSummary, "earlier talk")

	require.Equal(t, base, buildSystemPrompt(ChatThread{}, persona))
}

func TestMemorySitsAfterTranscriptBeforeLatestUser(t *testing.T) {
	persona := "Role: Chief of Staff."
	memory := "Open: call dentist & optometrist."
	notes := []string{"notes/budget.md", "notes/groceries.md"}
	thread := ChatThread{Msgs: []Msg{
		{Role: "user", Content: "earlier", Sender: "P"},
		{Role: "assistant", Content: "noted"},
		{Role: "user", Content: "what's open", Sender: "P"},
	}}
	sys := buildSystemPrompt(thread, persona)
	first := assembleTurnMessages(sys, memory, notes, thread.Msgs, "", 0, len(thread.Msgs))
	require.Equal(t, "system", first[0].Role)
	require.Contains(t, first[0].Content, "--- PERSONA.md ---\n"+persona)
	require.NotContains(t, first[0].Content, memory)
	require.Equal(t, []string{"system", "user", "assistant", "user", "user"}, rolesOf(first))
	require.Contains(t, first[1].Content, "earlier")
	require.Equal(t, "noted", first[2].Content)
	require.Contains(t, first[3].Content, "Workspace notes: notes/budget.md, notes/groceries.md")
	require.Contains(t, first[3].Content, memory)
	require.NotContains(t, first[3].Content, "&amp;")
	require.Contains(t, first[4].Content, "what's open")
	require.Contains(t, first[4].Content, "<message")

	// A memory edit changes the memory message only. The transcript before it,
	// and the user message after it, stay byte-for-byte.
	edited := "Open: dentist booked."
	second := assembleTurnMessages(sys, edited, notes, thread.Msgs, "", 0, len(thread.Msgs))
	require.Equal(t, first[:3], second[:3])
	require.Contains(t, second[3].Content, edited)
	require.Equal(t, first[4], second[4])

	// Tool rounds append after the user message, so the memory slot does not move.
	withTool := append(append([]Msg{}, thread.Msgs...), Msg{Role: "assistant", Content: "looking"})
	third := assembleTurnMessages(sys, memory, notes, withTool, "", 0, len(thread.Msgs))
	require.Equal(t, first, third[:len(first)])
	require.Equal(t, "assistant", third[len(third)-1].Role)
	require.Equal(t, "looking", third[len(third)-1].Content)
}

func rolesOf(msgs []openrouter.Message) []string {
	out := make([]string, len(msgs))
	for i, m := range msgs {
		out[i] = m.Role
	}
	return out
}

func TestModelSeesTimeOfTheMessageItAnswers(t *testing.T) {
	llm := newMockLLM(t)
	expectText(llm, "ok")
	stamp := "2026-09-29T12:30:00-07:00"
	thread := ChatThread{Msgs: []Msg{{Role: "user", Content: "what time is it", Sender: "P", ChatID: 1, Time: stamp}}}
	env := InboundEnvelope{Timestamp: time.Now(), ChatID: 1, Sender: "P", Channel: "telegram"}
	_, _, _, err := chatWithTools(context.Background(), llm, "m", thread, env, &Registry{}, "", "", "")
	require.NoError(t, err)

	req := llm.request(0)
	require.Equal(t, "system", req.Messages[0].Role)
	require.NotContains(t, req.Messages[0].Content, "Current date and time")
	last := req.Messages[len(req.Messages)-1]
	require.Equal(t, "user", last.Role)
	require.Contains(t, last.Content, `time="`+stamp+`"`)
	require.Contains(t, last.Content, `weekday="Tuesday"`)
}

func TestStripAssistantEnvelopes(t *testing.T) {
	parents := "Safeway, UPS if there's time.\n\n<message sender=\"Alex M\" sender_id=\"1000000001\" chat_id=\"-1000000003\" message_id=\"934\" time=\"2026-10-07T10:08:11-07:00\" weekday=\"Wednesday\">\nAlso I have stuff to drop at my parents house\n</message>"
	require.Equal(t, "Safeway, UPS if there's time.", stripAssistantEnvelopes(parents))

	two := "a\n<message sender=\"A\">one</message>\n\nb\n<message sender=\"A\">Thank you!</message>\n"
	got := stripAssistantEnvelopes(two)
	require.NotContains(t, got, "<message")
	require.NotContains(t, got, "Thank you")
	require.Contains(t, got, "a")
	require.Contains(t, got, "b")

	require.Equal(t, "hello", stripAssistantEnvelopes("hello\n<message sender=\"A\">no close"))
	plain := "no tags here\n"
	require.Equal(t, plain, stripAssistantEnvelopes(plain))
}

func TestAssistantReplyDropsForgedEnvelope(t *testing.T) {
	llm := newMockLLM(t)
	forged := "UPS if there's time.\n\n<message sender=\"Alex M\" message_id=\"936\" time=\"2026-10-07T10:08:26-07:00\" weekday=\"Wednesday\">\nThank you!\n</message>"
	expectText(llm, forged)
	thread := ChatThread{Msgs: []Msg{{Role: "user", Content: "remind him", Sender: "Alex M", SenderID: 1, ChatID: 1, MessageID: 5, Time: "2026-10-07T10:07:58-07:00"}}}
	msgs, reply, _, err := chatWithTools(context.Background(), llm, "m", thread, InboundEnvelope{}, &Registry{}, "", "", "")
	require.NoError(t, err)
	require.Equal(t, "UPS if there's time.", reply)
	require.NotEmpty(t, msgs)
	require.Equal(t, "UPS if there's time.", msgs[len(msgs)-1].Content)
	require.NotContains(t, msgs[len(msgs)-1].Content, "<message")
}

func TestEnvelopeOnlyAssistantStaysSilent(t *testing.T) {
	llm := newMockLLM(t)
	expectText(llm, "<message sender=\"Alex M\" message_id=\"934\">\nAlso I have stuff to drop at my parents house\n</message>")
	thread := ChatThread{Msgs: []Msg{{Role: "user", Content: "list", Sender: "Alex M", Time: "2026-10-07T10:07:48-07:00"}}}
	msgs, reply, _, err := chatWithTools(context.Background(), llm, "m", thread, InboundEnvelope{}, &Registry{}, "", "", "")
	require.NoError(t, err)
	require.Equal(t, "[[no response]]", reply)
	require.Empty(t, msgs)
}

func TestStandingToolCallsAreNotPersistedInTranscript(t *testing.T) {
	layout := testLayout(t)
	ws := NewWorkspace(layout.Root)
	require.NoError(t, os.WriteFile(layout.MemoryMD, []byte("Open: payroll\n"), 0o600))
	reg := &Registry{}
	require.NoError(t, registerBuiltinTools(reg, layout, ws))

	// Even if the model emits intermediate prose alongside edit_file, only the final
	// reply should persist (preventing duplicate assistant bubbles in state.json).
	llm := newMockLLM(t)
	round0 := toolResp("c1", "edit_file", `{"path":"MEMORY.md","old_text":"Open: payroll\n","new_text":"Payroll: done\n"}`)
	round0.Choices[0].Message.Content = "Marking payroll done."
	llm.On("ChatCompletion", mock.Anything, requestWithRole("tool")).Return(textResp("Payroll marked done."), nil).Once()
	llm.On("ChatCompletion", mock.Anything, mock.Anything).Return(round0, nil).Once()

	thread := ChatThread{Msgs: []Msg{{Role: "user", Content: "Payroll done"}}}
	msgs, reply, _, err := chatWithTools(context.Background(), llm, "m", thread, InboundEnvelope{}, reg, "", "Open: payroll\n", layout.Root)
	require.NoError(t, err)
	require.Equal(t, "Payroll marked done.", reply)
	require.Equal(t, "Payroll: done\n", ws.LoadMemory())
	require.Len(t, msgs, 1)
	require.Equal(t, "assistant", msgs[0].Role)
	require.Equal(t, "Payroll marked done.", msgs[0].Content)
	require.Empty(t, msgs[0].ToolCalls)
}

func TestFailedTurnDoesNotPersistDanglingToolCalls(t *testing.T) {
	layout := testLayout(t)
	require.NoError(t, os.WriteFile(layout.MemoryMD, []byte("hello\n"), 0o600))
	llm := newMockLLM(t)
	llm.On("ChatCompletion", mock.Anything, mock.Anything).Return(toolResp("c1", "list_files", `{}`), nil).Once()
	llm.On("ChatCompletion", mock.Anything, mock.Anything).Return((*openrouter.ChatCompletionResponse)(nil), context.DeadlineExceeded).Once()

	app, bot := newTestApp(t, layout, 12345, nil, llm)
	bot.On("SendChatAction", int64(12345), "typing").Return(nil).Maybe()
	bot.On("SendMessage", int64(12345), "That took too long, so I stopped.").Return(nil).Once()

	app.acceptUpdate(userUpdate(1, 12345, "Sup"))
	app.wg.Wait()

	thread := app.state.Threads["12345"]
	require.Len(t, thread.Msgs, 1)
	require.Equal(t, "user", thread.Msgs[0].Role)
	require.Equal(t, "Sup", thread.Msgs[0].Content)
}

func TestEmptyAssistantReplyDoesNotPersistBlankMsg(t *testing.T) {
	llm := newMockLLM(t)
	expectText(llm, "   ")
	thread := ChatThread{Msgs: []Msg{{Role: "user", Content: "You see how we're not responding?", Sender: "Preetam", Time: "2026-10-25T12:05:00-07:00"}}}
	msgs, reply, _, err := chatWithTools(context.Background(), llm, "m", thread, InboundEnvelope{}, &Registry{}, "", "", "")
	require.NoError(t, err)
	require.Empty(t, reply)
	require.Empty(t, msgs)
}

func TestHistoryHidesForgedEnvelopeFromModel(t *testing.T) {
	llm := newMockLLM(t)
	expectText(llm, "ok")
	forged := "UPS if there's time.\n\n<message sender=\"Alex M\" message_id=\"934\" time=\"2026-10-07T10:08:11-07:00\" weekday=\"Wednesday\">\nAlso I have stuff to drop at my parents house\n</message>"
	thread := ChatThread{Msgs: []Msg{
		{Role: "user", Content: "the list", Sender: "Alex M", SenderID: 7, ChatID: 1, MessageID: 3, Time: "2026-10-07T10:07:48-07:00"},
		{Role: "assistant", Content: forged},
		{Role: "user", Content: "where did my parents come in", Sender: "Alex M", SenderID: 7, ChatID: 1, MessageID: 4, Time: "2026-10-07T10:08:36-07:00"},
	}}
	_, _, _, err := chatWithTools(context.Background(), llm, "m", thread, InboundEnvelope{}, &Registry{}, "", "", "")
	require.NoError(t, err)
	req := llm.request(0)
	var assistant string
	var user string
	for _, m := range req.Messages {
		if m.Role == "assistant" {
			assistant += m.Content
		}
		if m.Role == "user" {
			user += m.Content
		}
	}
	require.NotContains(t, assistant, "<message")
	require.NotContains(t, assistant, "parents")
	require.Contains(t, assistant, "UPS if there's time.")
	require.Contains(t, user, "<message")
	require.Contains(t, user, "where did my parents come in")
}

func TestBackupStandingFileOncePerDay(t *testing.T) {
	root := t.TempDir()
	src := filepath.Join(root, "MEMORY.md")
	dir := filepath.Join(root, "backups", "memory")
	loc := loadTimezone()
	day1 := time.Date(2026, time.September, 29, 0, 5, 0, 0, loc)

	require.NoError(t, os.WriteFile(src, []byte("v1"), 0o600))
	wrote, err := backupStandingFile(src, dir, "MEMORY", day1, 30)
	require.NoError(t, err)
	require.True(t, wrote)
	got, err := os.ReadFile(filepath.Join(dir, "MEMORY-2026-09-29.md"))
	require.NoError(t, err)
	require.Equal(t, "v1", string(got))
	info, err := os.Stat(filepath.Join(dir, "MEMORY-2026-09-29.md"))
	require.NoError(t, err)
	require.Equal(t, os.FileMode(0o600), info.Mode().Perm())

	// A later check the same day neither rewrites the copy nor reports one.
	require.NoError(t, os.WriteFile(src, []byte("v2"), 0o600))
	wrote, err = backupStandingFile(src, dir, "MEMORY", day1.Add(10*time.Hour), 30)
	require.NoError(t, err)
	require.False(t, wrote)
	got, err = os.ReadFile(filepath.Join(dir, "MEMORY-2026-09-29.md"))
	require.NoError(t, err)
	require.Equal(t, "v1", string(got))

	// The next day gets its own copy, and the live file is untouched.
	wrote, err = backupStandingFile(src, dir, "MEMORY", day1.Add(24*time.Hour), 30)
	require.NoError(t, err)
	require.True(t, wrote)
	got, err = os.ReadFile(filepath.Join(dir, "MEMORY-2026-09-30.md"))
	require.NoError(t, err)
	require.Equal(t, "v2", string(got))
	live, err := os.ReadFile(src)
	require.NoError(t, err)
	require.Equal(t, "v2", string(live))
}

func TestBackupStandingFileKeepsNewestAndIgnoresOtherFiles(t *testing.T) {
	root := t.TempDir()
	src := filepath.Join(root, "MEMORY.md")
	dir := filepath.Join(root, "backups", "memory")
	require.NoError(t, os.WriteFile(src, []byte("body"), 0o600))
	require.NoError(t, os.MkdirAll(dir, 0o700))
	other := filepath.Join(dir, "notes.txt")
	require.NoError(t, os.WriteFile(other, []byte("keep me"), 0o600))

	loc := loadTimezone()
	for d := 1; d <= 5; d++ {
		now := time.Date(2026, time.September, d, 0, 5, 0, 0, loc)
		_, err := backupStandingFile(src, dir, "MEMORY", now, 3)
		require.NoError(t, err)
	}

	entries, err := os.ReadDir(dir)
	require.NoError(t, err)
	var names []string
	for _, e := range entries {
		names = append(names, e.Name())
	}
	require.Equal(t, []string{"MEMORY-2026-09-03.md", "MEMORY-2026-09-04.md", "MEMORY-2026-09-05.md", "notes.txt"}, names)
}

func TestBackupStandingFileSkipsEmptyAndMissing(t *testing.T) {
	root := t.TempDir()
	src := filepath.Join(root, "MEMORY.md")
	dir := filepath.Join(root, "backups", "memory")
	now := time.Date(2026, time.September, 29, 0, 5, 0, 0, loadTimezone())

	wrote, err := backupStandingFile(src, dir, "MEMORY", now, 30)
	require.NoError(t, err)
	require.False(t, wrote)

	require.NoError(t, os.WriteFile(src, nil, 0o600))
	wrote, err = backupStandingFile(src, dir, "MEMORY", now, 30)
	require.NoError(t, err)
	require.False(t, wrote)
	_, statErr := os.Stat(dir)
	require.True(t, errors.Is(statErr, os.ErrNotExist), "nothing to back up, so no directory either")

	wrote, err = backupStandingFile("", dir, "MEMORY", now, 30)
	require.NoError(t, err)
	require.False(t, wrote)
	wrote, err = backupStandingFile(src, "", "MEMORY", now, 30)
	require.NoError(t, err)
	require.False(t, wrote)
}

// mockWorkspace is a testify/mock implementation of WorkspaceStore for testing
// TurnEngine and app behavior without filesystem I/O.
type mockWorkspace struct {
	mock.Mock
}

func (m *mockWorkspace) LoadPersona() string    { return m.Called().String(0) }
func (m *mockWorkspace) LoadMemory() string     { return m.Called().String(0) }
func (m *mockWorkspace) Load(rel string) string { return m.Called(rel).String(0) }
func (m *mockWorkspace) Notes() []string        { return m.Called().Get(0).([]string) }
func (m *mockWorkspace) List(dir string) (string, error) {
	args := m.Called(dir)
	return args.String(0), args.Error(1)
}
func (m *mockWorkspace) Write(rel, content string) (string, error) {
	args := m.Called(rel, content)
	return args.String(0), args.Error(1)
}
func (m *mockWorkspace) Edit(rel, oldText, newText string) (string, error) {
	args := m.Called(rel, oldText, newText)
	return args.String(0), args.Error(1)
}
func (m *mockWorkspace) RegisterTools(r *Registry) error { return m.Called(r).Error(0) }

func TestTurnEngineInjectsNotesFromMockWorkspace(t *testing.T) {
	ws := &mockWorkspace{}
	ws.Test(t)
	t.Cleanup(func() { ws.AssertExpectations(t) })
	ws.On("Notes").Return([]string{"notes/budget.md", "notes/groceries.md"}).Once()

	llm := newMockLLM(t)
	expectText(llm, "Got it.")

	engine := &TurnEngine{
		Client:    llm,
		Model:     "m",
		Registry:  &Registry{},
		Workspace: ws,
	}
	thread := ChatThread{Msgs: []Msg{{Role: "user", Content: "status", Sender: "P"}}}
	_, reply, _, err := engine.RunTurn(context.Background(), thread, InboundEnvelope{}, "Concise.", "Open: dental.")
	require.NoError(t, err)
	require.Equal(t, "Got it.", reply)

	req := llm.request(0)
	require.Contains(t, req.Messages[1].Content, "Workspace notes: notes/budget.md, notes/groceries.md")
	require.Contains(t, req.Messages[1].Content, "Open: dental.")
}
