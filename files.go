package main

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
)

const (
	maxOutboundFiles = 5
	maxOutboundBytes = 20 << 20
	// maxImageBytes is the largest image sent to the model. Larger image files are refused.
	maxImageBytes = 5 << 20
)

// OutboundFile is a file the current turn will send after the text reply.
type OutboundFile struct {
	Path string
	Kind string // "photo" or "document"
}

// FileSink collects files a tool wants delivered on this turn.
type FileSink struct {
	mu    sync.Mutex
	files []OutboundFile
}

type fileSinkKey struct{}

func WithFileSink(ctx context.Context, sink *FileSink) context.Context {
	return context.WithValue(ctx, fileSinkKey{}, sink)
}

func fileSinkFrom(ctx context.Context) *FileSink {
	sink, _ := ctx.Value(fileSinkKey{}).(*FileSink)
	return sink
}

func (s *FileSink) Add(f OutboundFile) error {
	if s == nil {
		return fmt.Errorf("file delivery is not available")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.files) >= maxOutboundFiles {
		return fmt.Errorf("too many files in one reply")
	}
	s.files = append(s.files, f)
	return nil
}

func (s *FileSink) Files() []OutboundFile {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]OutboundFile, len(s.files))
	copy(out, s.files)
	return out
}

func registerSendFile(r *Registry, layout DataLayout) error {
	return r.Register(Tool{
		Name:        "send_file",
		Description: "Queue a file from the data directory to send to the user with your reply. path is relative to that directory, for example inbox/1-notes.txt. kind is document or photo.",
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"path": map[string]any{
					"type":        "string",
					"description": "Path relative to the data directory",
				},
				"kind": map[string]any{
					"type":        "string",
					"enum":        []string{"document", "photo"},
					"description": "document for any file, photo for an image",
				},
			},
			"required": []string{"path"},
		},
		Handler: func(ctx context.Context, args map[string]any) (string, error) {
			kind := strings.TrimSpace(stringArg(args, "kind"))
			if kind == "" {
				kind = "document"
			}
			if kind != "document" && kind != "photo" {
				return "", fmt.Errorf("kind must be document or photo")
			}
			abs, err := resolveDataFile(layout.Root, stringArg(args, "path"))
			if err != nil {
				return "", err
			}
			if kind == "photo" && !isImageFile(abs) {
				return "", fmt.Errorf("photo requires a .jpg, .png, .gif, or .webp file")
			}
			if err := fileSinkFrom(ctx).Add(OutboundFile{Path: abs, Kind: kind}); err != nil {
				return "", err
			}
			return fmt.Sprintf("Queued %s as a %s. It will be sent with your reply.", filepath.Base(abs), kind), nil
		},
	})
}

func resolveDataFile(root, rel string) (string, error) {
	rel = strings.TrimSpace(rel)
	if rel == "" {
		return "", fmt.Errorf("path is required")
	}
	if filepath.IsAbs(rel) {
		return "", fmt.Errorf("path must be relative to the data directory")
	}
	root = filepath.Clean(root)
	abs := filepath.Clean(filepath.Join(root, rel))
	if !pathWithin(root, abs) {
		return "", fmt.Errorf("path is outside the data directory")
	}
	fi, err := os.Lstat(abs)
	if err != nil {
		return "", fmt.Errorf("file not found")
	}
	if fi.Mode()&os.ModeSymlink != 0 {
		resolved, err := filepath.EvalSymlinks(abs)
		if err != nil {
			return "", fmt.Errorf("file not found")
		}
		resolved = filepath.Clean(resolved)
		if !pathWithin(root, resolved) {
			return "", fmt.Errorf("path is outside the data directory")
		}
		abs = resolved
		fi, err = os.Stat(abs)
		if err != nil {
			return "", fmt.Errorf("file not found")
		}
	}
	if fi.IsDir() {
		return "", fmt.Errorf("path is a directory")
	}
	if fi.Size() > maxOutboundBytes {
		return "", fmt.Errorf("file is too large")
	}
	return abs, nil
}

func pathWithin(root, target string) bool {
	rel, err := filepath.Rel(root, target)
	if err != nil {
		return false
	}
	return rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator))
}

func inboundName(messageID int, original string) string {
	base := filepath.Base(strings.TrimSpace(original))
	if base == "." || base == "" || base == string(filepath.Separator) {
		base = "file"
	}
	base = strings.Map(func(r rune) rune {
		switch r {
		case '/', '\\', ':', '*', '?', '"', '<', '>', '|':
			return '_'
		}
		if r < 32 {
			return '_'
		}
		return r
	}, base)
	ext := filepath.Ext(base)
	if len(base) > 80 {
		keep := 80 - len(ext)
		if keep < 1 {
			base = "file"
		} else {
			base = base[:keep] + ext
		}
	}
	return fmt.Sprintf("%d-%s", messageID, base)
}

func isImageFile(path string) bool {
	switch strings.ToLower(filepath.Ext(path)) {
	case ".jpg", ".jpeg", ".png", ".gif", ".webp":
		return true
	default:
		return false
	}
}
