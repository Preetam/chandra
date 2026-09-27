package main

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"github.com/Preetam/chandra/openrouter"
)

// toolExecTimeout bounds one handler. Tests shorten it.
var toolExecTimeout = 20 * time.Second

// ToolHandler runs one tool. args is the decoded JSON object from the model.
// Credentials stay inside the handler; they are not part of the schema.
type ToolHandler func(ctx context.Context, args map[string]any) (string, error)

// Tool is one capability the model can call.
// Confirm requires a later /confirm before Handler runs. Use that for
// purchases, messages to other people, and anything else that should not
// happen on the model's say-so.
type Tool struct {
	Name        string
	Description string
	Parameters  map[string]any
	Handler     ToolHandler
	Confirm     bool
}

// Registry is the process-wide tool list. Telegram delivery and the model
// loop only see Definitions and Call.
type Registry struct {
	tools []Tool
}

func (r *Registry) Register(t Tool) error {
	if t.Name == "" || t.Handler == nil {
		return fmt.Errorf("tool %q needs a name and a handler", t.Name)
	}
	if _, ok := r.lookup(t.Name); ok {
		return fmt.Errorf("duplicate tool %q", t.Name)
	}
	r.tools = append(r.tools, t)
	return nil
}

func (r *Registry) lookup(name string) (Tool, bool) {
	for _, t := range r.tools {
		if t.Name == name {
			return t, true
		}
	}
	return Tool{}, false
}

func (r *Registry) Definitions() []openrouter.Tool {
	out := make([]openrouter.Tool, 0, len(r.tools))
	for _, t := range r.tools {
		out = append(out, openrouter.Tool{
			Type: "function",
			Function: &openrouter.ToolFunction{
				Name:        t.Name,
				Description: t.Description,
				Parameters:  t.Parameters,
			},
		})
	}
	return out
}

// serverTools are executed by OpenRouter inside the chat request.
// Search is capped so one turn cannot keep looking. Fetch is capped the same way,
// and a page is cut off before it fills the transcript.
func serverTools() []openrouter.Tool {
	return []openrouter.Tool{
		{
			Type: "openrouter:web_search",
			Parameters: map[string]any{
				"max_uses":    3,
				"max_results": 5,
			},
		},
		{
			Type: "openrouter:web_fetch",
			Parameters: map[string]any{
				"max_uses":           2,
				"max_content_tokens": 8000,
			},
		},
	}
}

func serverToolBudget() *int {
	n := 5
	return &n
}

func localToolCalls(calls []openrouter.ToolCall) []openrouter.ToolCall {
	if len(calls) == 0 {
		return nil
	}
	local := make([]openrouter.ToolCall, 0, len(calls))
	for _, tc := range calls {
		if strings.HasPrefix(tc.Type, "openrouter:") || strings.HasPrefix(tc.Function.Name, "openrouter:") {
			continue
		}
		local = append(local, tc)
	}
	return local
}

// Call runs a registered tool once. It does not retry. Confirmation is
// enforced by the model loop, which skips Call until /confirm.
func (r *Registry) Call(ctx context.Context, name, rawArgs string) (string, error) {
	t, ok := r.lookup(name)
	if !ok {
		return "", fmt.Errorf("unknown tool %q", name)
	}
	args, err := parseToolArgs(rawArgs)
	if err != nil {
		return "", err
	}
	ctx, cancel := context.WithTimeout(ctx, toolExecTimeout)
	defer cancel()
	return t.Handler(ctx, args)
}

// registerBuiltinTools adds the tools that ship with the bot.
// A later capability, including Mazaa, is another Register call.
func registerBuiltinTools(r *Registry, layout DataLayout) error {
	if err := registerAlwaysTools(r, layout.AlwaysMD); err != nil {
		return err
	}
	if err := registerReadFile(r, layout.Root); err != nil {
		return err
	}
	return registerSendFile(r, layout)
}

func stringArg(args map[string]any, key string) string {
	s, _ := args[key].(string)
	return s
}

type propDef struct {
	name, typ, desc string
}

func prop(name, typ, desc string) propDef { return propDef{name, typ, desc} }

func requiredProps(ps ...propDef) map[string]any {
	props := map[string]any{}
	req := make([]string, 0, len(ps))
	for _, p := range ps {
		props[p.name] = map[string]any{"type": p.typ, "description": p.desc}
		req = append(req, p.name)
	}
	return map[string]any{"type": "object", "properties": props, "required": req}
}

func optionalProps(ps ...propDef) map[string]any {
	props := map[string]any{}
	for _, p := range ps {
		props[p.name] = map[string]any{"type": p.typ, "description": p.desc}
	}
	return map[string]any{"type": "object", "properties": props}
}

func parseToolArgs(raw string) (map[string]any, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return map[string]any{}, nil
	}
	var m map[string]any
	if err := json.Unmarshal([]byte(raw), &m); err != nil {
		return nil, fmt.Errorf("invalid arguments: %w", err)
	}
	if m == nil {
		m = map[string]any{}
	}
	return m, nil
}
