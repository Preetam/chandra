package main

import (
	"bytes"
	"context"
	"encoding/json"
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
)

type scriptLLM struct {
	mu   sync.Mutex
	reqs []openrouter.ChatCompletionRequest
	fn   func(req *openrouter.ChatCompletionRequest) (*openrouter.ChatCompletionResponse, error)
}

func (s *scriptLLM) ChatCompletion(ctx context.Context, req *openrouter.ChatCompletionRequest) (*openrouter.ChatCompletionResponse, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	s.mu.Lock()
	s.reqs = append(s.reqs, *req)
	s.mu.Unlock()
	return s.fn(req)
}

func (s *scriptLLM) count() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.reqs)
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

func toolThenText(id, name, args, final string) func(*openrouter.ChatCompletionRequest) (*openrouter.ChatCompletionResponse, error) {
	return func(req *openrouter.ChatCompletionRequest) (*openrouter.ChatCompletionResponse, error) {
		for _, m := range req.Messages {
			if m.Role == "tool" {
				return textResp(final), nil
			}
		}
		return toolResp(id, name, args), nil
	}
}

type fakeBot struct {
	mu      sync.Mutex
	texts   []string
	docs    []string
	photos  []string
	replies []int
	payload []byte
	fileID  string
}

func (f *fakeBot) SendMessage(chatID int64, text string) error {
	return f.SendReply(chatID, text, 0)
}

func (f *fakeBot) SendReply(chatID int64, text string, replyTo int) error {
	f.mu.Lock()
	f.texts = append(f.texts, text)
	f.replies = append(f.replies, replyTo)
	f.mu.Unlock()
	return nil
}

func (f *fakeBot) SendChatAction(chatID int64, action string) error { return nil }

func (f *fakeBot) SendPhoto(chatID int64, path string) error {
	f.mu.Lock()
	f.photos = append(f.photos, path)
	f.mu.Unlock()
	return nil
}

func (f *fakeBot) SendDocument(chatID int64, path string) error {
	f.mu.Lock()
	f.docs = append(f.docs, path)
	f.mu.Unlock()
	return nil
}

func (f *fakeBot) DownloadFile(ctx context.Context, fileID, dest string, maxBytes int64) error {
	f.mu.Lock()
	f.fileID = fileID
	b := f.payload
	f.mu.Unlock()
	if len(b) == 0 {
		b = []byte("file-bytes")
	}
	return os.WriteFile(dest, b, 0o600)
}

func (f *fakeBot) joined() string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return strings.Join(f.texts, "\n")
}

func waitText(t *testing.T, bot *fakeBot, substr string) {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		if strings.Contains(bot.joined(), substr) {
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %q, got %q", substr, bot.joined())
}

func testLayout(t *testing.T) DataLayout {
	t.Helper()
	root := t.TempDir()
	layout := DataLayout{
		Root:     root,
		State:    filepath.Join(root, "state.json"),
		Inbox:    filepath.Join(root, "inbox"),
		AlwaysMD: filepath.Join(root, "ALWAYS.md"),
	}
	if err := layout.EnsureDirs(); err != nil {
		t.Fatal(err)
	}
	return layout
}

func newTestApp(t *testing.T, layout DataLayout, allowed int64, reg *Registry, llm completer) (*app, *fakeBot) {
	t.Helper()
	if reg == nil {
		reg = &Registry{}
		if err := registerBuiltinTools(reg, layout); err != nil {
			t.Fatal(err)
		}
	}
	bot := &fakeBot{}
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	state, err := loadState(layout.State)
	if err != nil {
		t.Fatal(err)
	}
	return &app{
		bot:      bot,
		llm:      llm,
		model:    "test-model",
		layout:   layout,
		registry: reg,
		allowed:  map[int64]struct{}{allowed: {}},
		state:    state,
		root:     ctx,
		runs:     map[string]*chatRun{},
		queues:   map[string][]Update{},
		gen:      map[string]int{},
	}, bot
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
	llm := &scriptLLM{fn: toolThenText("call_abc", "echo", `{"text":"hi"}`, "the tool said hi")}
	reg := &Registry{}
	if err := reg.Register(Tool{
		Name: "echo", Parameters: optionalProps(),
		Handler: func(ctx context.Context, args map[string]any) (string, error) {
			return "hi", nil
		},
	}); err != nil {
		t.Fatal(err)
	}
	thread := ChatThread{Msgs: []Msg{{Role: "user", Content: "say hi"}}}
	env := InboundEnvelope{Timestamp: time.Now(), ChatID: 1, Sender: "p", Channel: "telegram"}
	_, reply, _, err := chatWithTools(context.Background(), llm, "m", thread, env, reg, "", "")
	if err != nil {
		t.Fatal(err)
	}
	if reply != "the tool said hi" {
		t.Fatalf("reply %q", reply)
	}
	if llm.count() != 2 {
		t.Fatalf("rounds %d", llm.count())
	}
	var toolMsg *openrouter.Message
	for i := range llm.reqs[1].Messages {
		m := &llm.reqs[1].Messages[i]
		if m.Role == "tool" {
			toolMsg = m
		}
	}
	if toolMsg == nil || toolMsg.ToolCallID != "call_abc" || toolMsg.Content != "hi" {
		t.Fatalf("tool message %+v", toolMsg)
	}
}

func TestToolErrorIsReturnedToModel(t *testing.T) {
	llm := &scriptLLM{fn: toolThenText("call_err", "echo", `{}`, "it failed")}
	reg := &Registry{}
	if err := reg.Register(Tool{
		Name: "echo", Parameters: optionalProps(),
		Handler: func(ctx context.Context, args map[string]any) (string, error) {
			return "", fmt.Errorf("disk full")
		},
	}); err != nil {
		t.Fatal(err)
	}
	thread := ChatThread{Msgs: []Msg{{Role: "user", Content: "go"}}}
	_, reply, _, err := chatWithTools(context.Background(), llm, "m", thread, InboundEnvelope{Timestamp: time.Now()}, reg, "", "")
	if err != nil {
		t.Fatal(err)
	}
	if reply != "it failed" {
		t.Fatalf("reply %q", reply)
	}
	found := false
	for _, m := range llm.reqs[1].Messages {
		if m.Role == "tool" && m.ToolCallID == "call_err" && strings.Contains(m.Content, "disk full") {
			found = true
		}
	}
	if !found {
		t.Fatal("model did not see the tool error")
	}
}

func TestInvalidToolArgsAreNotRetried(t *testing.T) {
	calls := 0
	llm := &scriptLLM{fn: toolThenText("call_bad", "echo", `not-json`, "bad args")}
	reg := &Registry{}
	if err := reg.Register(Tool{
		Name: "echo", Parameters: optionalProps(),
		Handler: func(ctx context.Context, args map[string]any) (string, error) {
			calls++
			return "nope", nil
		},
	}); err != nil {
		t.Fatal(err)
	}
	_, _, _, err := chatWithTools(context.Background(), llm, "m", ChatThread{Msgs: []Msg{{Role: "user", Content: "go"}}}, InboundEnvelope{Timestamp: time.Now()}, reg, "", "")
	if err != nil {
		t.Fatal(err)
	}
	if calls != 0 {
		t.Fatalf("handler calls %d", calls)
	}
	for _, m := range llm.reqs[1].Messages {
		if m.Role == "tool" && strings.Contains(m.Content, "invalid arguments") {
			return
		}
	}
	t.Fatal("expected invalid arguments in the tool result")
}

func TestToolLoopBound(t *testing.T) {
	calls := 0
	llm := &scriptLLM{fn: func(req *openrouter.ChatCompletionRequest) (*openrouter.ChatCompletionResponse, error) {
		return toolResp("call_loop", "echo", `{}`), nil
	}}
	reg := &Registry{}
	if err := reg.Register(Tool{
		Name: "echo", Parameters: optionalProps(),
		Handler: func(ctx context.Context, args map[string]any) (string, error) {
			calls++
			return "again", nil
		},
	}); err != nil {
		t.Fatal(err)
	}
	_, _, _, err := chatWithTools(context.Background(), llm, "m", ChatThread{Msgs: []Msg{{Role: "user", Content: "go"}}}, InboundEnvelope{Timestamp: time.Now()}, reg, "", "")
	if err == nil || !strings.Contains(err.Error(), "exceeded") {
		t.Fatalf("err %v", err)
	}
	if calls != maxToolRoundLoops {
		t.Fatalf("calls %d", calls)
	}
}

func TestFollowUpKeepsContext(t *testing.T) {
	llm := &scriptLLM{fn: func(req *openrouter.ChatCompletionRequest) (*openrouter.ChatCompletionResponse, error) {
		return textResp("noted"), nil
	}}
	reg := &Registry{}
	env := InboundEnvelope{Timestamp: time.Now(), ChatID: 9, MessageID: 1, Sender: "p", Channel: "telegram"}
	thread := ChatThread{Msgs: []Msg{{Role: "user", Content: "the color is blue"}}}
	msgs, _, _, err := chatWithTools(context.Background(), llm, "m", thread, env, reg, "", "")
	if err != nil {
		t.Fatal(err)
	}
	thread.Msgs = append(thread.Msgs, msgs...)
	thread.Msgs = append(thread.Msgs, Msg{Role: "user", Content: "what color?"})
	_, _, _, err = chatWithTools(context.Background(), llm, "m", thread, env, reg, "", "")
	if err != nil {
		t.Fatal(err)
	}
	var blob strings.Builder
	for _, m := range llm.reqs[1].Messages {
		blob.WriteString(m.Content)
		blob.WriteByte('\n')
	}
	if !strings.Contains(blob.String(), "the color is blue") || !strings.Contains(blob.String(), "noted") {
		t.Fatalf("follow-up lost context: %s", blob.String())
	}
}

func TestConfirmDoesNotRunUntilCommand(t *testing.T) {
	calls := 0
	llm := &scriptLLM{fn: toolThenText("call_buy", "buy", `{"item":"tea"}`, "Reply /confirm to buy the tea.")}
	reg := &Registry{}
	if err := reg.Register(Tool{
		Name: "buy", Confirm: true, Parameters: optionalProps(),
		Handler: func(ctx context.Context, args map[string]any) (string, error) {
			calls++
			return "bought tea", nil
		},
	}); err != nil {
		t.Fatal(err)
	}
	_, reply, pending, err := chatWithTools(context.Background(), llm, "m", ChatThread{Msgs: []Msg{{Role: "user", Content: "buy tea"}}}, InboundEnvelope{Timestamp: time.Now()}, reg, "", "")
	if err != nil {
		t.Fatal(err)
	}
	if calls != 0 {
		t.Fatalf("handler ran before confirm: %d", calls)
	}
	if pending == nil || pending.Name != "buy" || !strings.Contains(pending.Args, "tea") {
		t.Fatalf("pending %+v", pending)
	}
	if !strings.Contains(reply, "/confirm") {
		t.Fatalf("reply %q", reply)
	}
}

func TestBuiltinToolsRegistered(t *testing.T) {
	reg := &Registry{}
	if err := registerBuiltinTools(reg, testLayout(t)); err != nil {
		t.Fatal(err)
	}
	names := map[string]bool{}
	for _, d := range reg.Definitions() {
		names[d.Function.Name] = true
	}
	for _, name := range []string{"send_file", "read_file", "read_always", "edit_always"} {
		if !names[name] {
			t.Fatalf("missing %s in %v", name, names)
		}
	}
	if names["write_always"] {
		t.Fatal("write_always should be edit_always")
	}
	if names["update_daily_memory"] {
		t.Fatalf("daily memory tool still registered: %v", names)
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
	mention := telegramHTML("[[Ankita|8812292699]], the cake is pink")
	if !strings.Contains(mention, `<a href="tg://user?id=8812292699">Ankita</a>`) || strings.Contains(mention, "[[") {
		t.Fatal(mention)
	}
	if telegramPlain("[[Ankita|8812292699]] said *hi*") != "Ankita said *hi*" {
		t.Fatal(telegramPlain("[[Ankita|8812292699]] said *hi*"))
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
			fmt.Fprint(w, `{"ok":false,"description":"Bad Request: can't parse entities"}`)
			return
		}
		fmt.Fprint(w, `{"ok":true}`)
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
	id, err := parseUserID("8691179416")
	if err != nil || id != 8691179416 {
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
	llm := &scriptLLM{fn: func(req *openrouter.ChatCompletionRequest) (*openrouter.ChatCompletionResponse, error) {
		t.Fatal("model should not be called")
		return nil, nil
	}}
	app, bot := newTestApp(t, layout, 7, nil, llm)
	app.acceptUpdate(userUpdate(1, 8, "hello"))
	waitText(t, bot, "This bot is private.")
	group := userUpdate(2, 7, "hello from a group")
	group.Message.Chat.Type = "group"
	group.Message.Chat.ID = 99
	app.acceptUpdate(group)
	waitText(t, bot, "This bot is private.")
	if llm.count() != 0 {
		t.Fatalf("llm calls %d", llm.count())
	}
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
	llm := &scriptLLM{fn: func(req *openrouter.ChatCompletionRequest) (*openrouter.ChatCompletionResponse, error) {
		var blob strings.Builder
		for _, m := range req.Messages {
			blob.WriteString(m.Content)
			blob.WriteByte('\n')
		}
		if strings.Contains(blob.String(), "what color") && strings.Contains(blob.String(), "blue") {
			return textResp("blue"), nil
		}
		return textResp("noted"), nil
	}}
	app, bot := newTestApp(t, layout, 7, nil, llm)
	app.allowed[8] = struct{}{}
	app.groupID = -100

	first := userUpdate(1, 7, "the color is blue")
	first.Message.Chat.ID = -100
	first.Message.Chat.Type = "supergroup"
	app.acceptUpdate(first)
	waitText(t, bot, "noted")

	second := userUpdate(2, 8, "what color?")
	second.Message.Chat.ID = -100
	second.Message.Chat.Type = "supergroup"
	second.Message.From.Username = "wife"
	app.acceptUpdate(second)
	waitText(t, bot, "blue")

	other := userUpdate(3, 7, "hello from another group")
	other.Message.Chat.ID = -200
	other.Message.Chat.Type = "group"
	app.acceptUpdate(other)

	stranger := userUpdate(4, 9, "hello")
	stranger.Message.Chat.ID = -100
	stranger.Message.Chat.Type = "supergroup"
	app.acceptUpdate(stranger)
	waitText(t, bot, "This bot is private.")
	if llm.count() != 2 {
		t.Fatalf("llm calls %d", llm.count())
	}
	var saw strings.Builder
	for _, m := range llm.reqs[1].Messages {
		saw.WriteString(m.Content)
		saw.WriteByte('\n')
	}
	if !strings.Contains(saw.String(), `sender="preetam"`) || !strings.Contains(saw.String(), `sender="wife"`) {
		t.Fatalf("senders missing: %s", saw.String())
	}
	if !strings.Contains(saw.String(), `sender_id="7"`) || !strings.Contains(saw.String(), `sender_id="8"`) {
		t.Fatalf("sender ids missing: %s", saw.String())
	}
}

func TestDuplicateUpdateRunsOnce(t *testing.T) {
	layout := testLayout(t)
	llm := &scriptLLM{fn: func(req *openrouter.ChatCompletionRequest) (*openrouter.ChatCompletionResponse, error) {
		return textResp("once"), nil
	}}
	app, bot := newTestApp(t, layout, 7, nil, llm)
	app.acceptUpdate(userUpdate(5, 7, "hello"))
	waitText(t, bot, "once")
	app.acceptUpdate(userUpdate(5, 7, "hello"))
	if llm.count() != 1 {
		t.Fatalf("llm calls %d", llm.count())
	}
}

func TestQueueThenFollowUp(t *testing.T) {
	layout := testLayout(t)
	entered := make(chan struct{}, 2)
	release := make(chan struct{})
	reg := &Registry{}
	if err := reg.Register(Tool{
		Name: "block", Parameters: optionalProps(),
		Handler: func(ctx context.Context, args map[string]any) (string, error) {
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
	llm := &scriptLLM{fn: toolThenText("call_block", "block", `{}`, "done")}
	app, bot := newTestApp(t, layout, 7, reg, llm)
	app.acceptUpdate(userUpdate(1, 7, "first"))
	<-entered
	app.acceptUpdate(userUpdate(2, 7, "second"))
	if llm.count() != 1 {
		t.Fatalf("queued message started a second turn early: %d model calls", llm.count())
	}
	close(release)
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		if strings.Count(bot.joined(), "done") >= 2 {
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatalf("queued turn did not finish: %q", bot.joined())
}

func TestCancelStopsActiveTurn(t *testing.T) {
	layout := testLayout(t)
	entered := make(chan struct{})
	reg := &Registry{}
	if err := reg.Register(Tool{
		Name: "block", Parameters: optionalProps(),
		Handler: func(ctx context.Context, args map[string]any) (string, error) {
			close(entered)
			<-ctx.Done()
			return "", ctx.Err()
		},
	}); err != nil {
		t.Fatal(err)
	}
	llm := &scriptLLM{fn: toolThenText("call_block", "block", `{}`, "should not send")}
	app, bot := newTestApp(t, layout, 7, reg, llm)
	app.acceptUpdate(userUpdate(1, 7, "start work"))
	<-entered
	app.acceptUpdate(userUpdate(2, 7, "/cancel"))
	waitText(t, bot, "Cancelled.")
	if strings.Contains(bot.joined(), "should not send") {
		t.Fatal("cancelled turn still answered")
	}
}

func TestResetClearsConversation(t *testing.T) {
	layout := testLayout(t)
	entered := make(chan struct{})
	reg := &Registry{}
	if err := reg.Register(Tool{
		Name: "block", Parameters: optionalProps(),
		Handler: func(ctx context.Context, args map[string]any) (string, error) {
			close(entered)
			<-ctx.Done()
			return "", ctx.Err()
		},
	}); err != nil {
		t.Fatal(err)
	}
	llm := &scriptLLM{fn: toolThenText("call_block", "block", `{}`, "leftover")}
	app, bot := newTestApp(t, layout, 7, reg, llm)
	app.acceptUpdate(userUpdate(1, 7, "remember this secret phrase"))
	<-entered
	app.acceptUpdate(userUpdate(2, 7, "/reset"))
	waitText(t, bot, "Conversation cleared.")
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		dataMu.Lock()
		n := len(app.runs)
		dataMu.Unlock()
		if n == 0 {
			break
		}
		time.Sleep(5 * time.Millisecond)
	}
	loaded, err := loadState(layout.State)
	if err != nil {
		t.Fatal(err)
	}
	thread := loaded.Threads["7"]
	if len(thread.Msgs) != 0 || thread.Pending != nil {
		t.Fatalf("thread survived reset: %+v", thread)
	}
	if strings.Contains(bot.joined(), "leftover") {
		t.Fatal("reset turn still answered")
	}
}

func TestConfirmCommandRunsOnce(t *testing.T) {
	layout := testLayout(t)
	calls := 0
	var mu sync.Mutex
	reg := &Registry{}
	if err := reg.Register(Tool{
		Name: "buy", Confirm: true, Parameters: optionalProps(),
		Handler: func(ctx context.Context, args map[string]any) (string, error) {
			mu.Lock()
			calls++
			mu.Unlock()
			return "bought tea", nil
		},
	}); err != nil {
		t.Fatal(err)
	}
	llm := &scriptLLM{fn: toolThenText("call_buy", "buy", `{"item":"tea"}`, "Reply /confirm to buy the tea.")}
	app, bot := newTestApp(t, layout, 7, reg, llm)
	app.acceptUpdate(userUpdate(1, 7, "buy tea"))
	waitText(t, bot, "/confirm")
	mu.Lock()
	if calls != 0 {
		t.Fatalf("ran early: %d", calls)
	}
	mu.Unlock()
	app.acceptUpdate(userUpdate(2, 7, "/confirm"))
	waitText(t, bot, "bought tea")
	app.acceptUpdate(userUpdate(3, 7, "/confirm"))
	waitText(t, bot, "Nothing is waiting for confirmation.")
	mu.Lock()
	defer mu.Unlock()
	if calls != 1 {
		t.Fatalf("calls %d", calls)
	}
}

func TestConversationSurvivesRestart(t *testing.T) {
	layout := testLayout(t)
	llm := &scriptLLM{fn: func(req *openrouter.ChatCompletionRequest) (*openrouter.ChatCompletionResponse, error) {
		return textResp("noted"), nil
	}}
	app, bot := newTestApp(t, layout, 7, nil, llm)
	app.acceptUpdate(userUpdate(1, 7, "the color is blue"))
	waitText(t, bot, "noted")

	llm2 := &scriptLLM{fn: func(req *openrouter.ChatCompletionRequest) (*openrouter.ChatCompletionResponse, error) {
		var blob strings.Builder
		for _, m := range req.Messages {
			blob.WriteString(m.Content)
		}
		if !strings.Contains(blob.String(), "the color is blue") {
			return textResp("missing"), nil
		}
		return textResp("blue"), nil
	}}
	app2, bot2 := newTestApp(t, layout, 7, nil, llm2)
	app2.acceptUpdate(userUpdate(2, 7, "what color?"))
	waitText(t, bot2, "blue")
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
	llm := &scriptLLM{fn: toolThenText("call_file", "send_file", `{"path":"inbox/1-notes.txt"}`, "Sending today's note.")}
	app, bot := newTestApp(t, layout, 7, nil, llm)
	app.acceptUpdate(userUpdate(1, 7, "send me today's note"))
	waitText(t, bot, "Sending today's note.")
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		bot.mu.Lock()
		n := len(bot.docs)
		bot.mu.Unlock()
		if n == 1 {
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatal("document was not sent")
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
	llm := &holdLLM{started: started}
	reg := &Registry{}
	if err := reg.Register(Tool{
		Name: "buy", Confirm: true, Parameters: optionalProps(),
		Handler: func(ctx context.Context, args map[string]any) (string, error) {
			t.Fatal("confirmed action ran after cancel")
			return "", nil
		},
	}); err != nil {
		t.Fatal(err)
	}
	app, bot := newTestApp(t, layout, 7, reg, llm)
	app.acceptUpdate(userUpdate(1, 7, "buy tea"))
	<-started
	app.acceptUpdate(userUpdate(2, 7, "/cancel"))
	waitText(t, bot, "Cancelled.")
	loaded, err := loadState(layout.State)
	if err != nil {
		t.Fatal(err)
	}
	if loaded.Threads["7"].Pending != nil {
		t.Fatalf("pending survived cancel: %+v", loaded.Threads["7"].Pending)
	}
}

// holdLLM returns a confirmable tool call, then blocks until the turn is cancelled.
type holdLLM struct {
	started chan struct{}
}

func (h *holdLLM) ChatCompletion(ctx context.Context, req *openrouter.ChatCompletionRequest) (*openrouter.ChatCompletionResponse, error) {
	for _, m := range req.Messages {
		if m.Role == "tool" {
			close(h.started)
			<-ctx.Done()
			return nil, ctx.Err()
		}
	}
	return toolResp("call_buy", "buy", `{"item":"tea"}`), nil
}

func TestInboundPhotoIsPartOfTheConversation(t *testing.T) {
	layout := testLayout(t)
	llm := &scriptLLM{fn: func(req *openrouter.ChatCompletionRequest) (*openrouter.ChatCompletionResponse, error) {
		var blob strings.Builder
		for _, m := range req.Messages {
			blob.WriteString(m.Content)
		}
		if strings.Contains(blob.String(), "inbox/1-photo.jpg") {
			return textResp("got the photo"), nil
		}
		return textResp("missing"), nil
	}}
	app, bot := newTestApp(t, layout, 7, nil, llm)
	u := userUpdate(1, 7, "")
	u.Message.Photo = []PhotoSize{{FileID: "small", FileSize: 10}, {FileID: "big", FileSize: 20}}
	app.acceptUpdate(u)
	waitText(t, bot, "got the photo")
	saved, err := os.ReadFile(filepath.Join(layout.Inbox, "1-photo.jpg"))
	if err != nil {
		t.Fatal(err)
	}
	if string(saved) != "file-bytes" {
		t.Fatalf("saved %q", saved)
	}
}

func TestDownloadFile(t *testing.T) {
	const token = "secret-token"
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Query().Get("file_id") == "bad" {
			fmt.Fprintf(w, `{"ok":false,"description":"nope %s"}`, token)
			return
		}
		if strings.Contains(r.URL.Path, "/getFile") {
			fmt.Fprint(w, `{"ok":true,"result":{"file_path":"documents/note.txt","file_size":4}}`)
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

func TestAlwaysLoadedAndReplaced(t *testing.T) {
	layout := testLayout(t)
	if err := os.WriteFile(layout.AlwaysMD, []byte("be brief"), 0o600); err != nil {
		t.Fatal(err)
	}
	reg := &Registry{}
	if err := registerAlwaysTools(reg, layout.AlwaysMD); err != nil {
		t.Fatal(err)
	}
	prompt := buildSystemPrompt(time.Now(), ChatThread{}, loadAlways(layout.AlwaysMD))
	if !strings.Contains(prompt, "<always>") || !strings.Contains(prompt, "be brief") {
		t.Fatal(prompt)
	}
	if _, err := reg.Call(context.Background(), "edit_always", `{"changes":[{"old_text":"be brief","new_text":"prefer lists"}]}`); err != nil {
		t.Fatal(err)
	}
	if got := loadAlways(layout.AlwaysMD); got != "prefer lists" {
		t.Fatalf("got %q", got)
	}
	if err := ensureAlwaysMarkdown(layout.AlwaysMD); err != nil {
		t.Fatal(err)
	}
	if got := loadAlways(layout.AlwaysMD); got != "prefer lists" {
		t.Fatalf("ensure overwrote the file: %q", got)
	}
}

func TestEditAlwaysPatchesWithoutRewriting(t *testing.T) {
	layout := testLayout(t)
	original := "alpha\nbeta\ngamma\n"
	if err := os.WriteFile(layout.AlwaysMD, []byte(original), 0o600); err != nil {
		t.Fatal(err)
	}
	reg := &Registry{}
	if err := registerAlwaysTools(reg, layout.AlwaysMD); err != nil {
		t.Fatal(err)
	}
	_, err := reg.Call(context.Background(), "edit_always", `{"changes":[{"old_text":"beta","new_text":"BETA"},{"old_text":"gamma\n","new_text":"gamma\nmore\n"}]}`)
	if err != nil {
		t.Fatal(err)
	}
	if got := loadAlways(layout.AlwaysMD); got != "alpha\nBETA\ngamma\nmore\n" {
		t.Fatalf("got %q", got)
	}
	before := loadAlways(layout.AlwaysMD)
	_, err = reg.Call(context.Background(), "edit_always", `{"changes":[{"old_text":"missing","new_text":"x"}]}`)
	if err == nil {
		t.Fatal("missing text should fail")
	}
	_, err = reg.Call(context.Background(), "edit_always", `{"changes":[{"old_text":"a","new_text":""}]}`)
	if err == nil {
		t.Fatal("repeated text should fail")
	}
	_, err = reg.Call(context.Background(), "edit_always", `{"changes":[{"old_text":"alpha\nBETA","new_text":"x"},{"old_text":"BETA\ngamma","new_text":"y"}]}`)
	if err == nil {
		t.Fatal("overlapping text should fail")
	}
	if got := loadAlways(layout.AlwaysMD); got != before {
		t.Fatalf("failed edits changed the file: %q", got)
	}
	if _, err := reg.Call(context.Background(), "edit_always", `{"changes":[{"old_text":"more\n","new_text":""}]}`); err != nil {
		t.Fatal(err)
	}
	if got := loadAlways(layout.AlwaysMD); got != "alpha\nBETA\ngamma\n" {
		t.Fatalf("remove got %q", got)
	}
	if _, err := reg.Call(context.Background(), "edit_always", `{"changes":[{"old_text":"","new_text":"tail\n"}]}`); err != nil {
		t.Fatal(err)
	}
	if got := loadAlways(layout.AlwaysMD); got != "alpha\nBETA\ngamma\ntail\n" {
		t.Fatalf("append got %q", got)
	}
}

func TestEditAlwaysFillsAnEmptyFile(t *testing.T) {
	layout := testLayout(t)
	if err := os.WriteFile(layout.AlwaysMD, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	reg := &Registry{}
	if err := registerAlwaysTools(reg, layout.AlwaysMD); err != nil {
		t.Fatal(err)
	}
	if _, err := reg.Call(context.Background(), "edit_always", `{"changes":[{"old_text":"","new_text":"first\n"}]}`); err != nil {
		t.Fatal(err)
	}
	if got := loadAlways(layout.AlwaysMD); got != "first\n" {
		t.Fatalf("got %q", got)
	}
	if _, err := reg.Call(context.Background(), "edit_always", `{"changes":[{"old_text":"","new_text":""}]}`); err == nil {
		t.Fatal("empty change should fail")
	}
	if got := loadAlways(layout.AlwaysMD); got != "first\n" {
		t.Fatalf("empty change wrote %q", got)
	}
}

func TestEditAlwaysIndexAndTimes(t *testing.T) {
	layout := testLayout(t)
	if err := os.WriteFile(layout.AlwaysMD, []byte("a a a"), 0o600); err != nil {
		t.Fatal(err)
	}
	reg := &Registry{}
	if err := registerAlwaysTools(reg, layout.AlwaysMD); err != nil {
		t.Fatal(err)
	}
	if _, err := reg.Call(context.Background(), "edit_always", `{"changes":[{"old_text":"a","new_text":"b","index":1}]}`); err != nil {
		t.Fatal(err)
	}
	if got := loadAlways(layout.AlwaysMD); got != "a b a" {
		t.Fatalf("index got %q", got)
	}
	if _, err := reg.Call(context.Background(), "edit_always", `{"changes":[{"old_text":"a","new_text":"c","times":1}]}`); err != nil {
		t.Fatal(err)
	}
	if got := loadAlways(layout.AlwaysMD); got != "c b a" {
		t.Fatalf("times got %q", got)
	}
	if _, err := reg.Call(context.Background(), "edit_always", `{"changes":[{"old_text":"a","new_text":"d","index":-1}]}`); err != nil {
		t.Fatal(err)
	}
	if got := loadAlways(layout.AlwaysMD); got != "c b d" {
		t.Fatalf("all got %q", got)
	}
	if err := os.WriteFile(layout.AlwaysMD, []byte("a a a"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := reg.Call(context.Background(), "edit_always", `{"changes":[{"old_text":"a","new_text":"z","times":-1}]}`); err != nil {
		t.Fatal(err)
	}
	if got := loadAlways(layout.AlwaysMD); got != "z z z" {
		t.Fatalf("times all got %q", got)
	}
	if err := os.WriteFile(layout.AlwaysMD, []byte("a a"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := reg.Call(context.Background(), "edit_always", `{"changes":[{"old_text":"a","new_text":"q","index":4}]}`); err == nil {
		t.Fatal("out of range should fail")
	}
	if got := loadAlways(layout.AlwaysMD); got != "a a" {
		t.Fatalf("out of range wrote %q", got)
	}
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

	llm := &scriptLLM{fn: toolThenText("call_slow", "slow", `{}`, "the tool timed out")}
	reg := &Registry{}
	if err := reg.Register(Tool{
		Name: "slow", Parameters: optionalProps(),
		Handler: func(ctx context.Context, args map[string]any) (string, error) {
			<-ctx.Done()
			return "", ctx.Err()
		},
	}); err != nil {
		t.Fatal(err)
	}
	_, reply, _, err := chatWithTools(context.Background(), llm, "m", ChatThread{Msgs: []Msg{{Role: "user", Content: "go"}}}, InboundEnvelope{Timestamp: time.Now()}, reg, "", "")
	if err != nil {
		t.Fatal(err)
	}
	if reply != "the tool timed out" {
		t.Fatalf("reply %q", reply)
	}
	for _, m := range llm.reqs[1].Messages {
		if m.Role == "tool" && strings.Contains(m.Content, "timed out") {
			return
		}
	}
	t.Fatal("model did not see the timeout")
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
	llm := &scriptLLM{fn: func(req *openrouter.ChatCompletionRequest) (*openrouter.ChatCompletionResponse, error) {
		return textResp("got the photo"), nil
	}}
	app, bot := newTestApp(t, layout, 7, nil, llm)
	bot.payload = tinyJPEG(t)
	u := userUpdate(1, 7, "what is this?")
	u.Message.Photo = []PhotoSize{
		{FileID: "small", FileSize: 100},
		{FileID: "huge", FileSize: maxImageBytes + 1},
		{FileID: "fit", FileSize: 4000},
	}
	app.acceptUpdate(u)
	waitText(t, bot, "got the photo")

	bot.mu.Lock()
	gotID := bot.fileID
	bot.mu.Unlock()
	if gotID != "fit" {
		t.Fatalf("downloaded %q", gotID)
	}
	llm.mu.Lock()
	defer llm.mu.Unlock()
	var user *openrouter.Message
	for i := range llm.reqs[0].Messages {
		if llm.reqs[0].Messages[i].Role == "user" {
			user = &llm.reqs[0].Messages[i]
		}
	}
	if user == nil || len(user.Images) != 1 || !strings.HasPrefix(user.Images[0].URL, "data:image/jpeg;base64,") {
		t.Fatalf("image missing: %+v", user)
	}
	if !strings.Contains(user.Content, "what is this?") || !strings.Contains(user.Content, "inbox/1-photo.jpg") {
		t.Fatal(user.Content)
	}
	raw, err := json.Marshal(user)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(raw), `"image_url"`) {
		t.Fatalf("request content: %s", raw)
	}
}

func TestOversizedImageDocumentIsRefused(t *testing.T) {
	layout := testLayout(t)
	llm := &scriptLLM{fn: func(req *openrouter.ChatCompletionRequest) (*openrouter.ChatCompletionResponse, error) {
		return textResp("should not run"), nil
	}}
	app, bot := newTestApp(t, layout, 7, nil, llm)
	u := userUpdate(1, 7, "")
	u.Message.Document = &Document{FileID: "big", FileName: "scan.jpg", MimeType: "image/jpeg", FileSize: maxImageBytes + 1}
	app.acceptUpdate(u)
	waitText(t, bot, "Send it as a photo instead of a file.")
	if llm.count() != 0 {
		t.Fatalf("llm calls %d", llm.count())
	}
}

func TestOversizedPhotoIsRefused(t *testing.T) {
	layout := testLayout(t)
	llm := &scriptLLM{fn: func(req *openrouter.ChatCompletionRequest) (*openrouter.ChatCompletionResponse, error) {
		return textResp("should not run"), nil
	}}
	app, bot := newTestApp(t, layout, 7, nil, llm)
	u := userUpdate(1, 7, "look")
	u.Message.Photo = []PhotoSize{{FileID: "big", FileSize: maxImageBytes + 1}}
	app.acceptUpdate(u)
	waitText(t, bot, "That photo is too large for me to view.")
	if llm.count() != 0 {
		t.Fatalf("llm calls %d", llm.count())
	}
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
	llm := &scriptLLM{fn: toolThenText("call_x", "echo", `{}`, "described")}
	reg := &Registry{}
	if err := reg.Register(Tool{
		Name: "echo", Parameters: optionalProps(),
		Handler: func(ctx context.Context, args map[string]any) (string, error) {
			return "ok", nil
		},
	}); err != nil {
		t.Fatal(err)
	}
	thread := ChatThread{Msgs: []Msg{{Role: "user", Content: "what is this?", ImageRel: "inbox/1-photo.jpg"}}}
	_, reply, _, err := chatWithTools(context.Background(), llm, "m", thread, InboundEnvelope{Timestamp: time.Now()}, reg, "", layout.Root)
	if err != nil {
		t.Fatal(err)
	}
	if reply != "described" {
		t.Fatalf("reply %q", reply)
	}
	if len(llm.reqs) < 2 {
		t.Fatalf("rounds %d", len(llm.reqs))
	}
	var found bool
	for _, m := range llm.reqs[1].Messages {
		if m.Role == "user" && len(m.Images) == 1 {
			found = true
		}
	}
	if !found {
		t.Fatal("image dropped during the tool round")
	}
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
	llm := &scriptLLM{fn: toolThenText("call_read", "read_file", `{"path":"inbox/1-photo.jpg"}`, "a red pixel")}
	thread := ChatThread{Msgs: []Msg{{Role: "user", Content: "what is in the photo?"}}}
	_, reply, _, err := chatWithTools(context.Background(), llm, "m", thread, InboundEnvelope{Timestamp: time.Now()}, reg, "", layout.Root)
	if err != nil {
		t.Fatal(err)
	}
	if reply != "a red pixel" {
		t.Fatalf("reply %q", reply)
	}
	var tool *openrouter.Message
	for i := range llm.reqs[1].Messages {
		if llm.reqs[1].Messages[i].Role == "tool" {
			tool = &llm.reqs[1].Messages[i]
		}
	}
	if tool == nil || len(tool.Images) != 1 || !strings.HasPrefix(tool.Images[0].URL, "data:image/jpeg;base64,") {
		t.Fatalf("tool image: %+v", tool)
	}
	if strings.Contains(tool.Content, "base64,") {
		t.Fatal("image bytes were stored in the tool text")
	}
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
	llm := &scriptLLM{fn: func(req *openrouter.ChatCompletionRequest) (*openrouter.ChatCompletionResponse, error) {
		return textResp("ok"), nil
	}}
	thread := ChatThread{Msgs: []Msg{{Role: "user", Content: "what time does it open"}}}
	_, reply, _, err := chatWithTools(context.Background(), llm, "m", thread, InboundEnvelope{Timestamp: time.Now()}, &Registry{}, "", "")
	if err != nil {
		t.Fatal(err)
	}
	if reply != "ok" {
		t.Fatalf("reply %q", reply)
	}
	req := llm.reqs[0]
	if req.Reasoning == nil || !req.Reasoning.Enabled {
		t.Fatal("reasoning was not enabled")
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
	llm := &scriptLLM{fn: func(req *openrouter.ChatCompletionRequest) (*openrouter.ChatCompletionResponse, error) {
		for _, m := range req.Messages {
			if m.Role != "tool" {
				continue
			}
			var saw bool
			for _, am := range req.Messages {
				if am.Role == "assistant" && am.Reasoning == "keep this thought" && string(am.ReasoningDetails) == `[{"type":"reasoning.text"}]` {
					saw = true
				}
			}
			if !saw {
				return nil, fmt.Errorf("reasoning was not sent back with the tool result")
			}
			return textResp("done"), nil
		}
		resp := toolResp("call_1", "echo", `{}`)
		resp.Choices[0].Message.Reasoning = "keep this thought"
		resp.Choices[0].Message.ReasoningDetails = json.RawMessage(`[{"type":"reasoning.text"}]`)
		return resp, nil
	}}
	reg := &Registry{}
	if err := reg.Register(Tool{
		Name: "echo", Parameters: optionalProps(),
		Handler: func(ctx context.Context, args map[string]any) (string, error) {
			return "hi", nil
		},
	}); err != nil {
		t.Fatal(err)
	}
	thread := ChatThread{Msgs: []Msg{{Role: "user", Content: "go"}}}
	msgs, reply, _, err := chatWithTools(context.Background(), llm, "m", thread, InboundEnvelope{Timestamp: time.Now()}, reg, "", "")
	if err != nil {
		t.Fatal(err)
	}
	if reply != "done" {
		t.Fatalf("reply %q", reply)
	}
	raw, err := json.Marshal(msgs)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(raw), "keep this thought") || strings.Contains(string(raw), "reasoning") {
		t.Fatalf("reasoning was stored: %s", raw)
	}
}

func TestServerToolCallIsNotRunLocally(t *testing.T) {
	llm := &scriptLLM{fn: func(req *openrouter.ChatCompletionRequest) (*openrouter.ChatCompletionResponse, error) {
		resp := toolResp("call_web", "openrouter:web_search", `{"query":"hours"}`)
		resp.Choices[0].Message.Content = "It opens at 9."
		resp.Choices[0].Message.ToolCalls[0].Type = "openrouter:web_search"
		return resp, nil
	}}
	_, reply, _, err := chatWithTools(context.Background(), llm, "m", ChatThread{Msgs: []Msg{{Role: "user", Content: "hours?"}}}, InboundEnvelope{Timestamp: time.Now()}, &Registry{}, "", "")
	if err != nil {
		t.Fatal(err)
	}
	if reply != "It opens at 9." {
		t.Fatalf("reply %q", reply)
	}
	if llm.count() != 1 {
		t.Fatalf("server tool was sent back to the model, rounds %d", llm.count())
	}
}

func TestReplyIsQuotedInTheSameThread(t *testing.T) {
	var saw string
	llm := &scriptLLM{fn: func(req *openrouter.ChatCompletionRequest) (*openrouter.ChatCompletionResponse, error) {
		for _, m := range req.Messages {
			if strings.Contains(m.Content, "<reply_to") {
				saw = m.Content
			}
		}
		return textResp("Five works."), nil
	}}
	app, bot := newTestApp(t, testLayout(t), 7, nil, llm)
	u := userUpdate(10, 7, "Can we leave at five?")
	u.Message.ReplyToMessage = &Message{
		MessageID: 3,
		Text:      "Flight leaves at 7:10.",
		From:      &User{ID: 8, Username: "ankita"},
	}
	app.acceptUpdate(u)
	waitText(t, bot, "Five works.")
	if !strings.Contains(saw, `<reply_to message_id="3" sender="ankita">Flight leaves at 7:10.</reply_to>`) {
		t.Fatal(saw)
	}
	if !strings.Contains(saw, "Can we leave at five?") {
		t.Fatal(saw)
	}
	bot.mu.Lock()
	defer bot.mu.Unlock()
	if len(bot.replies) != 1 || bot.replies[0] != 10 {
		t.Fatalf("replies %v", bot.replies)
	}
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
			fmt.Fprint(w, `{"ok":false,"description":"Bad Request: message to be replied not found"}`)
			return
		}
		fmt.Fprint(w, `{"ok":true}`)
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
