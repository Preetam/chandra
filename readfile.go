package main

import (
	"bytes"
	"context"
	"encoding/base64"
	"fmt"
	"image"
	"io"
	"os"
	"path/filepath"
	"strings"
	"unicode/utf8"
)

const (
	// maxReadTextBytes stays under the persisted tool-result cap so the truncation note survives.
	maxReadTextBytes = 24_000
	maxPDFBytes      = 10 << 20
)

type viewedFile struct {
	Rel  string
	MIME string
}

type viewSink struct {
	file viewedFile
	ok   bool
}

type viewSinkKey struct{}

func withViewSink(ctx context.Context, sink *viewSink) context.Context {
	return context.WithValue(ctx, viewSinkKey{}, sink)
}

func noteViewed(ctx context.Context, rel, mime string) {
	sink, _ := ctx.Value(viewSinkKey{}).(*viewSink)
	if sink == nil {
		return
	}
	sink.file = viewedFile{Rel: rel, MIME: mime}
	sink.ok = true
}

func registerReadFile(r *Registry, root string) error {
	return r.Register(Tool{
		Name:        "read_file",
		Description: "Read a file under the data directory. path is relative, for example inbox/320-photo.jpg. Text is returned as text and may be truncated. A JPEG, PNG, GIF, or PDF is attached to this result so you can see it. Other files are described but not read.",
		Parameters:  requiredProps(prop("path", "string", "Path relative to the data directory")),
		Handler: func(ctx context.Context, args map[string]any) (string, error) {
			if err := ctx.Err(); err != nil {
				return "", err
			}
			return readDataFile(ctx, root, stringArg(args, "path"))
		},
	})
}

func readDataFile(ctx context.Context, root, rel string) (string, error) {
	rel = strings.TrimSpace(rel)
	abs, err := resolveDataFile(root, rel)
	if err != nil {
		return "", err
	}
	rel = filepath.ToSlash(relPath(root, abs))
	fi, err := os.Stat(abs)
	if err != nil {
		return "", fmt.Errorf("file not found")
	}
	size := fi.Size()

	if mime, ok := sniffedImage(abs); ok {
		if size > maxImageBytes {
			return fmt.Sprintf("%s is a %s of %d bytes, which is too large to view.", rel, mime, size), nil
		}
		noteViewed(ctx, rel, mime)
		return fmt.Sprintf("Image %s (%s, %d bytes) is attached.", rel, mime, size), nil
	}
	if isPDF(abs) {
		if size > maxPDFBytes {
			return fmt.Sprintf("%s is a PDF of %d bytes, which is too large to view.", rel, size), nil
		}
		noteViewed(ctx, rel, "application/pdf")
		return fmt.Sprintf("PDF %s (%d bytes) is attached.", rel, size), nil
	}
	text, truncated, textOK := readTextPrefix(abs, size)
	if !textOK {
		return fmt.Sprintf("%s is %d bytes and is not text, a JPEG/PNG/GIF, or a PDF.", rel, size), nil
	}
	if text == "" {
		return "(empty)", nil
	}
	if truncated {
		text += fmt.Sprintf("\n\n… (truncated; file is %d bytes)", size)
	}
	return text, nil
}

func relPath(root, abs string) string {
	rel, err := filepath.Rel(root, abs)
	if err != nil {
		return abs
	}
	return rel
}

func sniffedImage(path string) (string, bool) {
	f, err := os.Open(path)
	if err != nil {
		return "", false
	}
	defer func() { _ = f.Close() }()
	_, format, err := image.DecodeConfig(f)
	if err != nil {
		return "", false
	}
	switch format {
	case "jpeg":
		return "image/jpeg", true
	case "png":
		return "image/png", true
	case "gif":
		return "image/gif", true
	default:
		return "", false
	}
}

func isPDF(path string) bool {
	f, err := os.Open(path)
	if err != nil {
		return false
	}
	defer func() { _ = f.Close() }()
	buf := make([]byte, 5)
	n, _ := io.ReadFull(f, buf)
	return bytes.HasPrefix(buf[:n], []byte("%PDF"))
}

func readTextPrefix(path string, size int64) (text string, truncated, ok bool) {
	f, err := os.Open(path)
	if err != nil {
		return "", false, false
	}
	defer func() { _ = f.Close() }()
	b, err := io.ReadAll(io.LimitReader(f, maxReadTextBytes+1))
	if err != nil {
		return "", false, false
	}
	truncated = int64(len(b)) > maxReadTextBytes || size > int64(len(b))
	if int64(len(b)) > maxReadTextBytes {
		b = b[:maxReadTextBytes]
	}
	b = trimToValidUTF8(b)
	if !looksLikeText(b) {
		return "", false, false
	}
	return string(b), truncated, true
}

func looksLikeText(b []byte) bool {
	if len(b) == 0 {
		return true
	}
	sample := b
	if len(sample) > 8192 {
		sample = sample[:8192]
	}
	if bytes.IndexByte(sample, 0) >= 0 {
		return false
	}
	return utf8.Valid(sample)
}

func trimToValidUTF8(b []byte) []byte {
	for i := 0; i < utf8.UTFMax && len(b) > 0 && !utf8.Valid(b); i++ {
		b = b[:len(b)-1]
	}
	return b
}

func pdfDataURL(root, rel string) (openName, dataURL string, ok bool) {
	abs, err := resolveDataFile(root, rel)
	if err != nil {
		return "", "", false
	}
	fi, err := os.Stat(abs)
	if err != nil || fi.Size() == 0 || fi.Size() > maxPDFBytes || !isPDF(abs) {
		return "", "", false
	}
	b, err := os.ReadFile(abs)
	if err != nil {
		return "", "", false
	}
	return filepath.Base(abs), "data:application/pdf;base64," + base64.StdEncoding.EncodeToString(b), true
}
