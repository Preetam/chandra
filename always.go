package main

import (
	"context"
	"fmt"
	"os"
)

const (
	alwaysContextMaxBytes = 32000
	alwaysWriteMaxBytes   = 64000
)

const defaultAlwaysMarkdown = `# Standing instructions

Chandra loads this file on every turn. Replace it with write_always.
`

func ensureAlwaysMarkdown(path string) error {
	if path == "" {
		return nil
	}
	_, err := os.Stat(path)
	if err == nil {
		return nil
	}
	if !os.IsNotExist(err) {
		return err
	}
	return atomicWriteFile(path, []byte(defaultAlwaysMarkdown), 0600)
}

func loadAlways(path string) string {
	b, err := os.ReadFile(path)
	if err != nil || len(b) == 0 {
		return ""
	}
	s := string(b)
	if len(s) > alwaysContextMaxBytes {
		s = s[:alwaysContextMaxBytes] + "\n\n… (ALWAYS.md truncated for context size)\n"
	}
	return s
}

func registerAlwaysTools(r *Registry, path string) error {
	if err := r.Register(Tool{
		Name:        "read_always",
		Description: "Read ALWAYS.md, the standing instructions loaded on every turn.",
		Parameters:  optionalProps(),
		Handler: func(ctx context.Context, args map[string]any) (string, error) {
			if err := ctx.Err(); err != nil {
				return "", err
			}
			s := loadAlways(path)
			if s == "" {
				return "(empty)", nil
			}
			return s, nil
		},
	}); err != nil {
		return err
	}
	return r.Register(Tool{
		Name:        "write_always",
		Description: "Replace ALWAYS.md with the full new text. The file is loaded on every later turn, so include everything that should remain.",
		Parameters:  requiredProps(prop("content", "string", "Full new ALWAYS.md body")),
		Handler: func(ctx context.Context, args map[string]any) (string, error) {
			if err := ctx.Err(); err != nil {
				return "", err
			}
			content, ok := args["content"].(string)
			if !ok {
				return "", fmt.Errorf("content is required")
			}
			if len(content) > alwaysWriteMaxBytes {
				return "", fmt.Errorf("content is too large")
			}
			if err := atomicWriteFile(path, []byte(content), 0600); err != nil {
				return "", err
			}
			return "ALWAYS.md updated. It will be loaded on the next message.", nil
		},
	})
}
