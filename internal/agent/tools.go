package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"path/filepath"
	"strings"
	"time"

	"github.com/Preetam/chandra/internal/workspace"
	"github.com/Preetam/chandra/openrouter"
)

// ToolExecTimeout bounds one local tool execution. Tests may shorten it.
var ToolExecTimeout = 20 * time.Second

// ToolHandler executes one tool call and returns its structured ToolResult.
type ToolHandler func(ctx context.Context, args map[string]any) (ToolResult, error)

var (
	errNotVisible     = errors.New("this chat cannot open that path")
	errSharedReadOnly = errors.New("a 1:1 chat cannot change shared files; write under its private folder instead")
)

type accessKey struct{}

// WithAccess records what the turn's file tools may open and change.
func WithAccess(ctx context.Context, access workspace.Access) context.Context {
	return context.WithValue(ctx, accessKey{}, access)
}

func readablePath(ctx context.Context, rel string) (string, error) {
	access, _ := ctx.Value(accessKey{}).(workspace.Access)
	if !access.CanRead(rel) {
		return "", errNotVisible
	}

	return rel, nil
}

func writablePath(ctx context.Context, rel string) (string, error) {
	access, _ := ctx.Value(accessKey{}).(workspace.Access)
	if !access.CanRead(rel) {
		return "", errNotVisible
	}

	if !access.CanWrite(rel) {
		return "", errSharedReadOnly
	}

	return rel, nil
}

// Tool describes one local capability exposed to the model.
type Tool struct {
	Name        string
	Description string
	Parameters  map[string]any
	Handler     ToolHandler
	// Confirm defers execution until the user sends /confirm.
	Confirm bool
}

// Registry holds the process-wide list of registered local tools.
type Registry struct {
	tools []Tool
}

// Register adds t to r, rejecting empty names, nil handlers, or duplicates.
func (r *Registry) Register(t Tool) error {
	if t.Name == "" || t.Handler == nil {
		return fmt.Errorf("tool %q needs a name and a handler", t.Name)
	}
	if _, ok := r.Lookup(t.Name); ok {
		return fmt.Errorf("duplicate tool %q", t.Name)
	}
	r.tools = append(r.tools, t)
	return nil
}

// Lookup finds a registered tool by name.
func (r *Registry) Lookup(name string) (Tool, bool) {
	for _, t := range r.tools {
		if t.Name == name {
			return t, true
		}
	}
	return Tool{}, false
}

// Definitions returns OpenRouter tool definitions for all registered tools.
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

// Call parses rawArgs and invokes the named tool with ToolExecTimeout.
func (r *Registry) Call(ctx context.Context, name, rawArgs string) (ToolResult, error) {
	t, ok := r.Lookup(name)
	if !ok {
		return ToolResult{}, fmt.Errorf("unknown tool %q", name)
	}
	args, err := parseToolArgs(rawArgs)
	if err != nil {
		return ToolResult{}, err
	}
	callCtx, cancel := context.WithTimeout(ctx, ToolExecTimeout)
	defer cancel()
	return t.Handler(callCtx, args)
}

// RegisterBuiltinTools adds list_files, read_file, write_file, edit_file,
// delete_file, send_file, and mz_eval backed by ws.
func RegisterBuiltinTools(r *Registry, ws workspace.Store) error {
	builtins := []Tool{
		listFilesTool(ws),
		readFileTool(ws),
		writeFileTool(ws),
		editFileTool(ws),
		deleteFileTool(ws),
		sendFileTool(ws),
		evalTool(),
	}
	for _, t := range builtins {
		if err := r.Register(t); err != nil {
			return err
		}
	}
	return nil
}

func listFilesTool(ws workspace.Store) Tool {
	return Tool{
		Name:        ToolListFiles,
		Description: "List files in the workspace (PERSONA.md, MEMORY.md, notes/*, inbox/*). Pass an optional dir such as \"notes\", \"inbox\", or a 1:1 chat's own \"private/<chat_id>\".",
		Parameters:  OptionalProps(Prop("dir", "string", "Optional subdirectory relative to the data directory")),
		Handler: func(ctx context.Context, args map[string]any) (ToolResult, error) {
			if err := ctx.Err(); err != nil {
				return ToolResult{}, err
			}
			dir, err := readablePath(ctx, StringArg(args, "dir"))
			if err != nil {
				return ToolResult{}, err
			}

			out, err := ws.List(dir)
			return ToolResult{Text: out}, err
		},
	}
}

func readFileTool(ws workspace.Store) Tool {
	return Tool{
		Name:        ToolReadFile,
		Description: "Read a file under the data directory (e.g. notes/groceries.md or inbox/320-photo.jpg). Text is returned as text; JPEG, PNG, GIF, or PDF files are attached so you can see them.",
		Parameters:  RequiredProps(Prop("path", "string", "Path relative to the data directory")),
		Handler: func(ctx context.Context, args map[string]any) (ToolResult, error) {
			if err := ctx.Err(); err != nil {
				return ToolResult{}, err
			}
			rel, err := readablePath(ctx, StringArg(args, "path"))
			if err != nil {
				return ToolResult{}, err
			}

			res, err := ws.Read(rel)
			if err != nil {
				return ToolResult{}, err
			}
			return ToolResult{Text: res.Text, Viewed: res.Viewed}, nil
		},
	}
}

func writeFileTool(ws workspace.Store) Tool {
	return Tool{
		Name: ToolWriteFile,
		Description: "Create or overwrite a markdown file in the workspace (MEMORY.md, PERSONA.md, or notes/<name>.md). " +
			"Only store user-stated facts, confirmed dates, lists, or requested tool results tagged with [who, date].",
		Parameters: RequiredProps(
			Prop("path", "string", "Relative path: MEMORY.md, PERSONA.md, or notes/<name>.md"),
			Prop("content", "string", "Full file content"),
		),
		Handler: func(ctx context.Context, args map[string]any) (ToolResult, error) {
			if err := ctx.Err(); err != nil {
				return ToolResult{}, err
			}
			rel, err := writablePath(ctx, StringArg(args, "path"))
			if err != nil {
				return ToolResult{}, err
			}

			out, err := ws.Write(rel, StringArg(args, "content"))
			return ToolResult{Text: out}, err
		},
	}
}

func editFileTool(ws workspace.Store) Tool {
	return Tool{
		Name: ToolEditFile,
		Description: "Replace an exact substring in MEMORY.md, PERSONA.md, or notes/<name>.md. " +
			"Copy old_text verbatim from the raw file text so it matches once. Empty old_text appends new_text; empty new_text removes old_text.",
		Parameters: RequiredProps(
			Prop("path", "string", "Relative path: MEMORY.md, PERSONA.md, or notes/<name>.md"),
			Prop("old_text", "string", "Exact text to replace (empty to append)"),
			Prop("new_text", "string", "Replacement text (empty to remove)"),
		),
		Handler: func(ctx context.Context, args map[string]any) (ToolResult, error) {
			if err := ctx.Err(); err != nil {
				return ToolResult{}, err
			}
			rel, err := writablePath(ctx, StringArg(args, "path"))
			if err != nil {
				return ToolResult{}, err
			}

			out, err := ws.Edit(rel, StringArg(args, "old_text"), StringArg(args, "new_text"))
			return ToolResult{Text: out}, err
		},
	}
}

func deleteFileTool(ws workspace.Store) Tool {
	return Tool{
		Name:        ToolDeleteFile,
		Description: "Remove an obsolete note file under notes/ (archived to backups/deleted/). Cannot delete MEMORY.md, PERSONA.md, or inbox files.",
		Parameters:  RequiredProps(Prop("path", "string", "Relative path under notes/, e.g. notes/trip-dec.md")),
		Handler: func(ctx context.Context, args map[string]any) (ToolResult, error) {
			if err := ctx.Err(); err != nil {
				return ToolResult{}, err
			}
			rel, err := writablePath(ctx, StringArg(args, "path"))
			if err != nil {
				return ToolResult{}, err
			}

			out, err := ws.Delete(rel)
			return ToolResult{Text: out}, err
		},
	}
}

func sendFileTool(ws workspace.Store) Tool {
	return Tool{
		Name:        ToolSendFile,
		Description: "Queue a file from the data directory to send to the user with your reply. path is relative (e.g. inbox/1-notes.txt). kind is document or photo.",
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"path": map[string]any{"type": "string", "description": "Path relative to the data directory"},
				"kind": map[string]any{"type": "string", "enum": []string{"document", "photo"}, "description": "document for any file, photo for an image"},
			},
			"required": []string{"path"},
		},
		Handler: func(ctx context.Context, args map[string]any) (ToolResult, error) {
			if err := ctx.Err(); err != nil {
				return ToolResult{}, err
			}
			rel, err := readablePath(ctx, StringArg(args, "path"))
			if err != nil {
				return ToolResult{}, err
			}

			return queueOutboundFile(ws, rel, StringArg(args, "kind"))
		},
	}
}

func queueOutboundFile(ws workspace.Store, rel, kind string) (ToolResult, error) {
	kind = strings.TrimSpace(kind)
	if kind == "" {
		kind = "document"
	}
	if kind != "document" && kind != "photo" {
		return ToolResult{}, errors.New("kind must be document or photo")
	}
	abs, err := ws.ResolveRead(rel)
	if err != nil {
		return ToolResult{}, err
	}
	if kind == "photo" && !workspace.IsImageExt(abs) {
		return ToolResult{}, errors.New("photo requires a .jpg, .png, .gif, or .webp file")
	}
	return ToolResult{
		Text:     fmt.Sprintf("Queued %s as a %s. It will be sent with your reply.", filepath.Base(abs), kind),
		Outbound: []OutboundFile{{Path: abs, Kind: kind}},
	}, nil
}

// ServerTools returns OpenRouter-managed web search and fetch tools.
func ServerTools() []openrouter.Tool {
	return []openrouter.Tool{
		{
			Type:       "openrouter:web_search",
			Parameters: map[string]any{"max_uses": 3, "max_results": 5},
		},
		{
			Type:       "openrouter:web_fetch",
			Parameters: map[string]any{"engine": "parallel", "max_uses": 2, "max_content_tokens": 8000},
		},
	}
}

func serverToolBudget() *int {
	n := 5
	return &n
}

// LocalToolCalls filters out OpenRouter server-side tool calls.
func LocalToolCalls(calls []openrouter.ToolCall) []openrouter.ToolCall {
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

// IsStrippedWorkspaceTool reports workspace inspection tools stripped from
// persisted transcripts (list_files; text-only read_file is stripped separately).
// edit_file and write_file stay persisted so later turns know an edit happened.
func IsStrippedWorkspaceTool(name string) bool {
	return name == ToolListFiles
}

// IsWorkspaceWriteTool reports tools disallowed during read-only heartbeats.
func IsWorkspaceWriteTool(name string) bool {
	return name == ToolWriteFile || name == ToolEditFile || name == ToolDeleteFile
}

// StringArg extracts a string property from a decoded tool argument map.
func StringArg(args map[string]any, key string) string {
	s, _ := args[key].(string)
	return s
}

// PropDef describes one JSON-schema property for a tool parameter object.
type PropDef struct {
	Name, Type, Desc string
}

// Prop constructs a PropDef.
func Prop(name, typ, desc string) PropDef { return PropDef{name, typ, desc} }

// RequiredProps builds a JSON-schema object requiring all ps.
func RequiredProps(ps ...PropDef) map[string]any {
	props := map[string]any{}
	req := make([]string, 0, len(ps))
	for _, p := range ps {
		props[p.Name] = map[string]any{"type": p.Type, "description": p.Desc}
		req = append(req, p.Name)
	}
	return map[string]any{"type": "object", "properties": props, "required": req}
}

// OptionalProps builds a JSON-schema object with optional properties ps.
func OptionalProps(ps ...PropDef) map[string]any {
	props := map[string]any{}
	for _, p := range ps {
		props[p.Name] = map[string]any{"type": p.Type, "description": p.Desc}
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
