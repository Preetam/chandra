package agent_test

import (
	"bytes"
	"context"
	"errors"
	"image"
	"image/color"
	"image/jpeg"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/Preetam/chandra/internal/agent"
	"github.com/Preetam/chandra/internal/workspace"
	"github.com/Preetam/chandra/openrouter"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"
)

type mockCompleter struct {
	mock.Mock
	mu   sync.Mutex
	reqs []openrouter.ChatCompletionRequest
}

func newMockCompleter(t *testing.T) *mockCompleter {
	t.Helper()
	m := &mockCompleter{}
	m.Test(t)
	t.Cleanup(func() { m.AssertExpectations(t) })
	return m
}

func (m *mockCompleter) ChatCompletion(ctx context.Context, req *openrouter.ChatCompletionRequest) (*openrouter.ChatCompletionResponse, error) {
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

func (m *mockCompleter) request(i int) openrouter.ChatCompletionRequest {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.reqs[i]
}

type mockWorkspace struct {
	mock.Mock
}

func (m *mockWorkspace) Root() string           { return m.Called().String(0) }
func (m *mockWorkspace) LoadPersona() string    { return m.Called().String(0) }
func (m *mockWorkspace) LoadMemory() string     { return m.Called().String(0) }
func (m *mockWorkspace) Load(rel string) string { return m.Called(rel).String(0) }
func (m *mockWorkspace) Notes(int64) []string   { return m.Called().Get(0).([]string) }
func (m *mockWorkspace) List(dir string) (string, error) {
	a := m.Called(dir)
	return a.String(0), a.Error(1)
}
func (m *mockWorkspace) Write(rel, content string) (string, error) {
	a := m.Called(rel, content)
	return a.String(0), a.Error(1)
}
func (m *mockWorkspace) Edit(rel, o, n string) (string, error) {
	a := m.Called(rel, o, n)
	return a.String(0), a.Error(1)
}
func (m *mockWorkspace) Delete(rel string) (string, error) {
	a := m.Called(rel)
	return a.String(0), a.Error(1)
}
func (m *mockWorkspace) Read(rel string) (workspace.ReadResult, error) {
	a := m.Called(rel)
	return a.Get(0).(workspace.ReadResult), a.Error(1)
}
func (m *mockWorkspace) ResolveRead(rel string) (string, error) {
	a := m.Called(rel)
	return a.String(0), a.Error(1)
}
func (m *mockWorkspace) DataURL(rel string) (workspace.MediaURL, bool) {
	a := m.Called(rel)
	return a.Get(0).(workspace.MediaURL), a.Bool(1)
}
func (m *mockWorkspace) StatSize(rel string) (int64, bool) {
	a := m.Called(rel)
	return a.Get(0).(int64), a.Bool(1)
}

// mockStreamer is a completer that can also stream, like the real client.
type mockStreamer struct {
	*mockCompleter
}

func (m *mockStreamer) ChatCompletionStream(ctx context.Context, req *openrouter.ChatCompletionRequest,
	onEvent func(openrouter.StreamEvent)) (*openrouter.ChatCompletionResponse, error) {
	args := m.Called(ctx, req, onEvent)

	var resp *openrouter.ChatCompletionResponse
	if v := args.Get(0); v != nil {
		resp = v.(*openrouter.ChatCompletionResponse)
	}

	return resp, args.Error(1)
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

func requestWithToolRole() any {
	return mock.MatchedBy(func(req *openrouter.ChatCompletionRequest) bool {
		for _, msg := range req.Messages {
			if msg.Role == agent.RoleTool {
				return true
			}
		}
		return false
	})
}

func TestBuiltinToolsRegisteredAndClean(t *testing.T) {
	ws := workspace.New(workspace.NewLayout(t.TempDir()))
	reg := &agent.Registry{}
	require.NoError(t, agent.RegisterBuiltinTools(reg, ws))

	names := map[string]bool{}
	for _, d := range reg.Definitions() {
		names[d.Function.Name] = true
	}
	for _, want := range []string{"list_files", "read_file", "write_file", "edit_file", "send_file", "mz_eval"} {
		require.True(t, names[want], "missing %s", want)
	}
	for _, legacy := range []string{"read_memory", "edit_memory", "read_persona", "edit_persona", "read_always", "edit_always"} {
		require.False(t, names[legacy], "legacy %s still registered", legacy)
	}
}

func TestSystemPromptPrefixAndMemoryPlacement(t *testing.T) {
	persona := "Be concise & sharp."
	memory := "Open: call dentist & optometrist."
	notes := []string{"notes/budget.md", "notes/groceries.md"}

	base := agent.BuildSystemPrompt(agent.Thread{}, persona)
	require.NotContains(t, base, "Current date and time")
	require.Contains(t, base, "--- PERSONA.md ---\n"+persona)
	require.NotContains(t, base, "&amp;")
	require.NotContains(t, base, "--- MEMORY.md")

	withSummary := agent.BuildSystemPrompt(agent.Thread{Summary: "earlier"}, persona)
	require.True(t, strings.HasPrefix(withSummary, base))

	history := []agent.Message{
		{Role: "user", Content: "earlier", Sender: "P"},
		{Role: "assistant", Content: "noted"},
		{Role: "user", Content: "what's open", Sender: "P"},
	}
	first := agent.AssembleTurnMessages(base, memory, notes, history, nil, 0, len(history))
	require.Equal(t, []string{"system", "user", "assistant", "user", "user"}, rolesOf(first))
	require.Contains(t, first[3].Content, "Workspace notes: notes/budget.md, notes/groceries.md")
	require.Contains(t, first[3].Content, memory)
	require.NotContains(t, first[3].Content, "&amp;")
	require.Contains(t, first[4].Content, "what's open")

	second := agent.AssembleTurnMessages(base, "Open: booked.", notes, history, nil, 0, len(history))
	require.Equal(t, first[:3], second[:3])
	require.Equal(t, first[4], second[4])
}

func rolesOf(msgs []openrouter.Message) []string {
	out := make([]string, len(msgs))
	for i, m := range msgs {
		out[i] = m.Role
	}
	return out
}

func TestEngineRunTurnWithMockWorkspaceAndConfirmation(t *testing.T) {
	ws := &mockWorkspace{}
	ws.Test(t)
	t.Cleanup(func() { ws.AssertExpectations(t) })
	ws.On("Notes").Return([]string{"notes/groceries.md"}).Once()
	ws.On("DataURL", mock.Anything).Return(workspace.MediaURL{}, false).Maybe()

	calls := 0
	reg := &agent.Registry{}
	require.NoError(t, reg.Register(agent.Tool{
		Name: "buy", Confirm: true, Parameters: agent.OptionalProps(),
		Handler: func(_ context.Context, _ map[string]any) (agent.ToolResult, error) {
			calls++
			return agent.ToolResult{Text: "bought"}, nil
		},
	}))

	llm := newMockCompleter(t)
	llm.On("ChatCompletion", mock.Anything, requestWithToolRole()).Return(textResp("Reply /confirm."), nil).Once()
	llm.On("ChatCompletion", mock.Anything, mock.Anything).Return(toolResp("c1", "buy", `{"item":"tea"}`), nil).Once()

	engine := &agent.Engine{Client: llm, Model: "m", Registry: reg, Workspace: ws}
	out, err := engine.RunTurn(context.Background(), agent.Thread{Msgs: []agent.Message{{Role: "user", Content: "buy tea"}}}, agent.InboundEnvelope{}, "Concise.", "Open: dental.")
	require.NoError(t, err)
	require.Zero(t, calls)
	require.NotNil(t, out.Pending)
	require.Equal(t, "buy", out.Pending.Name)
	require.Equal(t, "Reply /confirm.", out.Reply)
	require.Equal(t, agent.EffortMax, llm.request(0).Reasoning.Effort)
	require.Contains(t, llm.request(0).Messages[1].Content, "Workspace notes: notes/groceries.md")
}

func TestEngineProgress(t *testing.T) {
	run := func(t *testing.T, llm *mockStreamer, progress func(openrouter.StreamEvent)) string {
		t.Helper()

		ws := &mockWorkspace{}
		ws.Test(t)
		ws.On("Notes").Return([]string{}).Once()
		ws.On("DataURL", mock.Anything).Return(workspace.MediaURL{}, false).Maybe()

		engine := &agent.Engine{Client: llm, Model: "m", Registry: &agent.Registry{}, Workspace: ws, Progress: progress}
		out, err := engine.RunTurn(t.Context(), agent.Thread{Msgs: []agent.Message{{Role: "user", Content: "hi"}}}, agent.InboundEnvelope{}, "", "")
		require.NoError(t, err)

		return out.Reply
	}

	t.Run("streams and reports events when someone is watching", func(t *testing.T) {
		llm := &mockStreamer{mockCompleter: newMockCompleter(t)}
		llm.On("ChatCompletionStream", mock.Anything, mock.Anything, mock.Anything).
			Run(func(args mock.Arguments) {
				args.Get(2).(func(openrouter.StreamEvent))(openrouter.StreamEvent{Reasoning: "Thinking."})
			}).Return(textResp("Done."), nil).Once()

		var events []openrouter.StreamEvent
		reply := run(t, llm, func(ev openrouter.StreamEvent) { events = append(events, ev) })

		assert.Equal(t, "Done.", reply)
		assert.Equal(t, []openrouter.StreamEvent{{Reasoning: "Thinking."}}, events)
	})

	t.Run("retries as an ordinary call when the stream fails", func(t *testing.T) {
		llm := &mockStreamer{mockCompleter: newMockCompleter(t)}
		llm.On("ChatCompletionStream", mock.Anything, mock.Anything, mock.Anything).Return(nil, errors.New("stream broke")).Once()
		llm.On("ChatCompletion", mock.Anything, mock.Anything).Return(textResp("Done."), nil).Once()

		assert.Equal(t, "Done.", run(t, llm, func(openrouter.StreamEvent) {}))
	})

	t.Run("does not stream when nobody is watching", func(t *testing.T) {
		llm := &mockStreamer{mockCompleter: newMockCompleter(t)}
		llm.On("ChatCompletion", mock.Anything, mock.Anything).Return(textResp("Done."), nil).Once()

		assert.Equal(t, "Done.", run(t, llm, nil))
	})
}

// A reply that edits several files one at a time needs many rounds.
func TestEngineFinishesATurnWithManyToolRounds(t *testing.T) {
	ws := &mockWorkspace{}
	ws.Test(t)
	ws.On("Notes").Return([]string{}).Once()
	ws.On("DataURL", mock.Anything).Return(workspace.MediaURL{}, false).Maybe()

	reg := &agent.Registry{}
	require.NoError(t, reg.Register(agent.Tool{
		Name: "save", Parameters: agent.OptionalProps(),
		Handler: func(context.Context, map[string]any) (agent.ToolResult, error) {
			return agent.ToolResult{Text: "saved"}, nil
		},
	}))

	llm := newMockCompleter(t)
	llm.On("ChatCompletion", mock.Anything, mock.Anything).Return(toolResp("c1", "save", `{}`), nil).Times(12)
	llm.On("ChatCompletion", mock.Anything, mock.Anything).Return(textResp("All saved."), nil).Once()

	engine := &agent.Engine{Client: llm, Model: "m", Registry: reg, Workspace: ws}
	out, err := engine.RunTurn(t.Context(), agent.Thread{Msgs: []agent.Message{{Role: "user", Content: "save these"}}}, agent.InboundEnvelope{}, "", "")
	require.NoError(t, err)
	assert.Equal(t, "All saved.", out.Reply)
}

func TestWorkspaceToolStrippingDropsIntermediateProse(t *testing.T) {
	layout := workspace.NewLayout(t.TempDir())
	require.NoError(t, layout.EnsureDirs())
	require.NoError(t, os.WriteFile(layout.MemoryMD, []byte("Open: payroll\n"), 0o600))
	ws := workspace.New(layout)

	reg := &agent.Registry{}
	require.NoError(t, agent.RegisterBuiltinTools(reg, ws))

	llm := newMockCompleter(t)
	r0 := toolResp("c1", "edit_file", `{"path":"MEMORY.md","old_text":"Open: payroll\n","new_text":"Payroll: done\n"}`)
	r0.Choices[0].Message.Content = "Draft intermediate prose."
	r0.Choices[0].Message.Reasoning = "private thinking"
	r0.Choices[0].Message.ReasoningDetails = []byte(`[{"type":"reasoning.text","text":"private thinking"}]`)
	llm.On("ChatCompletion", mock.Anything, requestWithToolRole()).Return(textResp("Payroll marked done."), nil).Once()
	llm.On("ChatCompletion", mock.Anything, mock.Anything).Return(r0, nil).Once()

	engine := &agent.Engine{Client: llm, Model: "m", Registry: reg, Workspace: ws}
	out, err := engine.RunTurn(context.Background(), agent.Thread{Msgs: []agent.Message{{Role: "user", Content: "Payroll done"}}}, agent.InboundEnvelope{}, "", "Open: payroll\n")
	require.NoError(t, err)
	require.Equal(t, "Payroll marked done.", out.Reply)
	require.Equal(t, "Payroll: done\n", ws.LoadMemory())
	// edit_file tool call + result stay persisted (preventing model amnesia on next turn),
	// while intermediate draft prose on the tool-call assistant message is cleared.
	require.Len(t, out.Persisted, 3)
	require.Empty(t, out.Persisted[0].Content)
	require.Len(t, out.Persisted[0].ToolCalls, 1)
	require.Equal(t, agent.ToolEditFile, out.Persisted[0].ToolCalls[0].Function.Name)
	require.Equal(t, agent.RoleTool, out.Persisted[1].Role)
	require.Equal(t, "Payroll marked done.", out.Persisted[2].Content)
	// Reasoning goes back to the model between tool rounds of the same turn but
	// does not outlive it. It is never saved to state.json, so keeping it in
	// memory would resend every past thought on every later request.
	require.Len(t, llm.request(1).Messages[3].ToolCalls, 1)
	require.Equal(t, "private thinking", llm.request(1).Messages[3].Reasoning)
	require.Empty(t, out.Persisted[0].Reasoning)
	require.Empty(t, out.Persisted[0].ReasoningDetails)
}

func TestReadFileAndSendFileReturnExplicitResults(t *testing.T) {
	layout := workspace.NewLayout(t.TempDir())
	require.NoError(t, layout.EnsureDirs())
	ws := workspace.New(layout)

	img := image.NewRGBA(image.Rect(0, 0, 2, 2))
	img.Set(0, 0, color.RGBA{R: 255, A: 255})
	var buf bytes.Buffer
	require.NoError(t, jpeg.Encode(&buf, img, nil))
	require.NoError(t, os.WriteFile(filepath.Join(layout.Inbox, "1-pic.jpg"), buf.Bytes(), 0o600))

	reg := &agent.Registry{}
	require.NoError(t, agent.RegisterBuiltinTools(reg, ws))

	llm := newMockCompleter(t)
	llm.On("ChatCompletion", mock.Anything, requestWithToolRole()).Return(textResp("Sent it."), nil).Once()
	llm.On("ChatCompletion", mock.Anything, mock.Anything).Return(toolResp("c1", "send_file", `{"path":"inbox/1-pic.jpg","kind":"photo"}`), nil).Once()

	engine := &agent.Engine{Client: llm, Model: "m", Registry: reg, Workspace: ws}
	out, err := engine.RunTurn(context.Background(), agent.Thread{Msgs: []agent.Message{{Role: "user", Content: "send pic"}}}, agent.InboundEnvelope{}, "", "")
	require.NoError(t, err)
	require.Len(t, out.Outbound, 1)
	require.Equal(t, "photo", out.Outbound[0].Kind)

	// read_file attaches the image on the next completion round with zero context.Value hacks.
	llm2 := newMockCompleter(t)
	llm2.On("ChatCompletion", mock.Anything, requestWithToolRole()).Return(textResp("Red pixel."), nil).Once()
	llm2.On("ChatCompletion", mock.Anything, mock.Anything).Return(toolResp("c2", "read_file", `{"path":"inbox/1-pic.jpg"}`), nil).Once()

	engine2 := &agent.Engine{Client: llm2, Model: "m", Registry: reg, Workspace: ws}
	out2, err := engine2.RunTurn(context.Background(), agent.Thread{Msgs: []agent.Message{{Role: "user", Content: "look"}}}, agent.InboundEnvelope{}, "", "")
	require.NoError(t, err)
	require.Equal(t, "Red pixel.", out2.Reply)
	var sawImg bool
	for _, m := range llm2.request(1).Messages {
		if m.Role == "tool" && len(m.Images) == 1 {
			sawImg = true
		}
	}
	require.True(t, sawImg)
}

func TestEnvelopeStrippingAndToolErrorPropagation(t *testing.T) {
	forged := "UPS if there's time.\n\n<message sender=\"Alex\">Thank you!</message>"
	require.Equal(t, "UPS if there's time.", agent.StripAssistantEnvelopes(forged))

	reg := &agent.Registry{}
	require.NoError(t, reg.Register(agent.Tool{
		Name: "fail", Parameters: agent.OptionalProps(),
		Handler: func(_ context.Context, _ map[string]any) (agent.ToolResult, error) {
			return agent.ToolResult{}, errors.New("disk full")
		},
	}))

	llm := newMockCompleter(t)
	llm.On("ChatCompletion", mock.Anything, requestWithToolRole()).Return(textResp("It failed."), nil).Once()
	llm.On("ChatCompletion", mock.Anything, mock.Anything).Return(toolResp("c1", "fail", `{}`), nil).Once()

	engine := &agent.Engine{Client: llm, Model: "m", Registry: reg}
	out, err := engine.RunTurn(context.Background(), agent.Thread{Msgs: []agent.Message{{Role: "user", Content: "go"}}}, agent.InboundEnvelope{}, "", "")
	require.NoError(t, err)
	require.Equal(t, "It failed.", out.Reply)

	hb := agent.BuildHeartbeatPrompt(time.Date(2026, time.December, 11, 7, 30, 0, 0, agent.LoadTimezone()), agent.DefaultHeartbeatMarkdown)
	require.Contains(t, hb, "never invent trips")
	require.NotContains(t, agent.DefaultHeartbeatMarkdown, "time-critical deadline arrives")
}

func TestReadOnlyToolsAndTextReadFileStripping(t *testing.T) {
	layout := workspace.NewLayout(t.TempDir())
	require.NoError(t, layout.EnsureDirs())
	ws := workspace.New(layout)
	_, err := ws.Write("notes/groceries.md", "# Groceries\n- milk\n")
	require.NoError(t, err)

	reg := &agent.Registry{}
	require.NoError(t, agent.RegisterBuiltinTools(reg, ws))

	llm := newMockCompleter(t)
	llm.On("ChatCompletion", mock.Anything, requestWithToolRole()).Return(textResp("Just milk."), nil).Once()
	llm.On("ChatCompletion", mock.Anything, mock.Anything).Return(toolResp("c1", "read_file", `{"path":"notes/groceries.md"}`), nil).Once()

	engine := &agent.Engine{Client: llm, Model: "m", Registry: reg, Workspace: ws, ReadOnlyTools: true}
	out, err := engine.RunTurn(context.Background(), agent.Thread{Msgs: []agent.Message{{Role: "user", Content: "list?"}}}, agent.InboundEnvelope{}, "", "")
	require.NoError(t, err)
	require.Equal(t, "Just milk.", out.Reply)

	// Text-only read_file on notes/ is stripped from persisted state.
	require.Len(t, out.Persisted, 1)
	require.Equal(t, "Just milk.", out.Persisted[0].Content)

	// ReadOnlyTools keeps identical tool definitions (for prefix caching) and
	// rejects write_file/edit_file at execution time instead.
	var sawEdit bool
	for _, tool := range llm.request(0).Tools {
		if tool.Function != nil && tool.Function.Name == agent.ToolEditFile {
			sawEdit = true
		}
	}
	require.True(t, sawEdit, "tool definitions must stay identical for prefix caching")

	llm2 := newMockCompleter(t)
	llm2.On("ChatCompletion", mock.Anything, requestWithToolRole()).Return(textResp("[[no response]]"), nil).Once()
	llm2.On("ChatCompletion", mock.Anything, mock.Anything).Return(toolResp("c2", agent.ToolEditFile, `{"path":"MEMORY.md","old_text":"","new_text":"nope"}`), nil).Once()
	eng2 := &agent.Engine{Client: llm2, Model: "m", Registry: reg, Workspace: ws, ReadOnlyTools: true}
	out2, err := eng2.RunTurn(context.Background(), agent.Thread{Msgs: []agent.Message{{Role: "user", Content: "hb"}}}, agent.InboundEnvelope{}, "", "")
	require.NoError(t, err)
	require.Equal(t, "[[no response]]", out2.Reply)
	require.Empty(t, ws.LoadMemory(), "read-only heartbeat must not mutate MEMORY.md")
}

func TestTrimToTokenLimitPreservesUserBoundary(t *testing.T) {
	big := strings.Repeat("x", 400) // ~100 tokens
	msgs := []agent.Message{
		{Role: "user", Content: big},
		{Role: "assistant", Content: "a1"},
		{Role: "tool", ToolCallID: "c1", Content: "t1"},
		{Role: "user", Content: "second"},
		{Role: "assistant", Content: "a2"},
	}
	got := agent.TrimToTokenLimit(msgs, 50)
	require.Len(t, got, 2)
	require.Equal(t, "user", got[0].Role)
	require.Equal(t, "second", got[0].Content)
	require.Equal(t, "a2", got[1].Content)
}

func TestUTF8SafeTruncationAndIdlePrompt(t *testing.T) {
	// Em-dash is 3 bytes in UTF-8; clipping at 400 bytes must never split a rune.
	longErr := errors.New(strings.Repeat("—", 200))
	clipped := agent.ClipToolErr(longErr)
	require.True(t, strings.HasSuffix(clipped, "…"))
	require.Equal(t, strings.ToValidUTF8(clipped, ""), clipped)

	longOut := strings.Repeat("—", agent.MaxToolResultChars)
	trunc := agent.TruncateToolResult(longOut)
	require.LessOrEqual(t, len(trunc), agent.MaxToolResultChars)
	require.Equal(t, strings.ToValidUTF8(trunc, ""), trunc)

	now := time.Date(2026, time.December, 12, 21, 30, 0, 0, agent.LoadTimezone())
	idle := agent.BuildIdleConsolidationPrompt(now, now.Add(-10*time.Minute).UTC())
	require.Contains(t, idle, "Post-chat memory consolidation")
	require.Contains(t, idle, "your replies since Saturday, Dec 12, 2026 21:20 PST")
	require.NotContains(t, idle, "2:30 AM")
}

func TestLastChatStart(t *testing.T) {
	const maxGap = 7 * time.Minute
	noon := time.Date(2026, time.December, 12, 12, 0, 0, 0, time.UTC)
	user := func(at time.Time) agent.Message {
		return agent.Message{Role: agent.RoleUser, Time: at.Format(time.RFC3339)}
	}
	reply := agent.Message{Role: agent.RoleAssistant}

	t.Run("goes back to the first message after a quiet gap", func(t *testing.T) {
		msgs := []agent.Message{
			user(noon.Add(-time.Hour)), reply,
			user(noon), reply, user(noon.Add(6 * time.Minute)), reply, user(noon.Add(12 * time.Minute)), reply,
		}
		assert.True(t, noon.Equal(agent.LastChatStart(msgs, maxGap)))
	})

	t.Run("covers everything when there was no gap", func(t *testing.T) {
		assert.True(t, noon.Equal(agent.LastChatStart([]agent.Message{user(noon), reply}, maxGap)))
	})

	t.Run("is zero without a user message", func(t *testing.T) {
		assert.True(t, agent.LastChatStart([]agent.Message{reply}, maxGap).IsZero())
	})
}

func TestPrivateChatFiles(t *testing.T) {
	setup := func(t *testing.T) (*workspace.FS, *agent.Registry) {
		t.Helper()

		layout := workspace.NewLayout(t.TempDir())
		require.NoError(t, layout.EnsureDirs())
		ws := workspace.New(layout)

		_, err := ws.Write("private/7/MEMORY.md", "- surprise dinner on the 23rd\n")
		require.NoError(t, err)
		_, err = ws.Write("private/7/notes/gift.md", "- green lamp\n")
		require.NoError(t, err)

		reg := &agent.Registry{}
		require.NoError(t, agent.RegisterBuiltinTools(reg, ws))

		return ws, reg
	}

	// ask runs one turn in chatID where the model reads the private note, and
	// returns the first request and what the tool told the model.
	ask := func(t *testing.T, chatID int64) (openrouter.ChatCompletionRequest, string) {
		t.Helper()

		ws, reg := setup(t)
		llm := newMockCompleter(t)
		llm.On("ChatCompletion", mock.Anything, requestWithToolRole()).Return(textResp("Done."), nil).Once()
		llm.On("ChatCompletion", mock.Anything, mock.Anything).
			Return(toolResp("c1", "read_file", `{"path":"private/7/notes/gift.md"}`), nil).Once()

		engine := &agent.Engine{Client: llm, Model: "m", Registry: reg, Workspace: ws}
		_, err := engine.RunTurn(t.Context(), agent.Thread{Msgs: []agent.Message{{Role: "user", Content: "gift?"}}},
			agent.InboundEnvelope{ChatID: chatID}, "", "Shared board.")
		require.NoError(t, err)

		second := llm.request(1).Messages

		return llm.request(0), second[len(second)-1].Content
	}

	prompt := func(req openrouter.ChatCompletionRequest) string {
		var all strings.Builder
		for _, m := range req.Messages {
			all.WriteString(m.Content)
		}

		return all.String()
	}

	t.Run("its own chat sees the private memory and notes", func(t *testing.T) {
		req, toolResult := ask(t, 7)

		assert.Contains(t, prompt(req), "Shared board.")
		assert.Contains(t, prompt(req), "surprise dinner")
		assert.Contains(t, prompt(req), "private/7/notes/gift.md")
		assert.Equal(t, "- green lamp\n", toolResult)
	})

	t.Run("the group sees none of it", func(t *testing.T) {
		req, toolResult := ask(t, -100)

		assert.Contains(t, prompt(req), "Shared board.")
		assert.NotContains(t, prompt(req), "surprise dinner")
		assert.NotContains(t, prompt(req), "gift.md")
		assert.NotContains(t, toolResult, "lamp")
	})

	t.Run("another private chat sees none of it", func(t *testing.T) {
		req, toolResult := ask(t, 8)

		assert.NotContains(t, prompt(req), "surprise dinner")
		assert.NotContains(t, prompt(req), "gift.md")
		assert.NotContains(t, toolResult, "lamp")
	})
}

func TestSharedFilesAreReadOnlyFromAPrivateChat(t *testing.T) {
	// edit runs one turn in chat 7 where the model appends to path, and returns
	// the workspace afterwards.
	edit := func(t *testing.T, hasGroup bool, path string) *workspace.FS {
		t.Helper()

		layout := workspace.NewLayout(t.TempDir())
		require.NoError(t, layout.EnsureDirs())
		ws := workspace.New(layout)
		reg := &agent.Registry{}
		require.NoError(t, agent.RegisterBuiltinTools(reg, ws))

		llm := newMockCompleter(t)
		llm.On("ChatCompletion", mock.Anything, requestWithToolRole()).Return(textResp("Done."), nil).Once()
		llm.On("ChatCompletion", mock.Anything, mock.Anything).
			Return(toolResp("c1", "edit_file", `{"path":"`+path+`","old_text":"","new_text":"added"}`), nil).Once()

		engine := &agent.Engine{Client: llm, Model: "m", Registry: reg, Workspace: ws, HasGroup: hasGroup}
		_, err := engine.RunTurn(t.Context(), agent.Thread{Msgs: []agent.Message{{Role: "user", Content: "note this"}}},
			agent.InboundEnvelope{ChatID: 7}, "", "")
		require.NoError(t, err)

		return ws
	}

	t.Run("shared memory and notes cannot be changed", func(t *testing.T) {
		assert.Empty(t, edit(t, true, "MEMORY.md").LoadMemory())
		assert.Empty(t, edit(t, true, "notes/groceries.md").Load("notes/groceries.md"))
	})

	t.Run("its own private files and the persona can", func(t *testing.T) {
		assert.Equal(t, "added", edit(t, true, "private/7/MEMORY.md").Load("private/7/MEMORY.md"))
		assert.Equal(t, "added", edit(t, true, "PERSONA.md").LoadPersona())
	})

	t.Run("with no group chat the one chat owns the shared files", func(t *testing.T) {
		assert.Equal(t, "added", edit(t, false, "MEMORY.md").LoadMemory())
	})
}
