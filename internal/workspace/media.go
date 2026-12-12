package workspace

import (
	"bytes"
	"encoding/base64"
	"fmt"
	"image"
	_ "image/gif"  // register GIF decoder for SniffImage
	_ "image/jpeg" // register JPEG decoder for SniffImage
	_ "image/png"  // register PNG decoder for SniffImage
	"io"
	"os"
	"path/filepath"
	"strings"
	"unicode/utf8"
)

// ViewedMedia describes an image or PDF opened by Read so the caller can
// attach it to a multimodal LLM message without side-channel context state.
type ViewedMedia struct {
	Rel  string
	MIME string
}

// ReadResult is the structured outcome of FS.Read.
type ReadResult struct {
	Text   string
	Viewed *ViewedMedia
}

// MediaURL is an encoded data URL ready to send to a multimodal model.
type MediaURL struct {
	Filename string
	MIME     string
	URL      string
	IsImage  bool
}

// Read inspects a workspace-relative file and returns either text content,
// a viewable image/PDF attachment descriptor, or a short summary for binaries.
func (f *FS) Read(rel string) (ReadResult, error) {
	abs, err := f.ResolveRead(rel)
	if err != nil {
		return ReadResult{}, err
	}
	cleanRel := relSlash(f.layout.Root, abs)
	fi, err := os.Stat(abs)
	if err != nil {
		return ReadResult{}, fmt.Errorf("file not found")
	}
	size := fi.Size()

	if mime, ok := SniffImage(abs); ok {
		return readImageResult(cleanRel, mime, size), nil
	}
	if IsPDF(abs) {
		return readPDFResult(cleanRel, size), nil
	}
	return readTextResult(abs, cleanRel, size), nil
}

func readImageResult(rel, mime string, size int64) ReadResult {
	if size > MaxImageBytes {
		return ReadResult{Text: fmt.Sprintf("%s is a %s of %d bytes, which is too large to view.", rel, mime, size)}
	}
	return ReadResult{
		Text:   fmt.Sprintf("Image %s (%s, %d bytes) is attached.", rel, mime, size),
		Viewed: &ViewedMedia{Rel: rel, MIME: mime},
	}
}

func readPDFResult(rel string, size int64) ReadResult {
	if size > MaxPDFBytes {
		return ReadResult{Text: fmt.Sprintf("%s is a PDF of %d bytes, which is too large to view.", rel, size)}
	}
	return ReadResult{
		Text:   fmt.Sprintf("PDF %s (%d bytes) is attached.", rel, size),
		Viewed: &ViewedMedia{Rel: rel, MIME: "application/pdf"},
	}
}

func readTextResult(abs, rel string, size int64) ReadResult {
	text, truncated, ok := readTextPrefix(abs, size)
	if !ok {
		return ReadResult{Text: fmt.Sprintf("%s is %d bytes and is not text, a JPEG/PNG/GIF, or a PDF.", rel, size)}
	}
	if text == "" {
		return ReadResult{Text: "(empty)"}
	}
	if truncated {
		text += fmt.Sprintf("\n\n… (truncated; file is %d bytes)", size)
	}
	return ReadResult{Text: text}
}

// DataURL encodes a viewable workspace image or PDF into a base64 data URL.
func (f *FS) DataURL(rel string) (MediaURL, bool) {
	if f == nil || f.layout.Root == "" {
		return MediaURL{}, false
	}
	abs, err := f.ResolveRead(rel)
	if err != nil {
		return MediaURL{}, false
	}
	fi, err := os.Stat(abs)
	if err != nil || fi.Size() == 0 {
		return MediaURL{}, false
	}
	if mime, ok := SniffImage(abs); ok && fi.Size() <= MaxImageBytes {
		return encodeDataURL(abs, mime, true)
	}
	if IsPDF(abs) && fi.Size() <= MaxPDFBytes {
		return encodeDataURL(abs, "application/pdf", false)
	}
	return MediaURL{}, false
}

func encodeDataURL(abs, mime string, isImage bool) (MediaURL, bool) {
	b, err := os.ReadFile(abs)
	if err != nil {
		return MediaURL{}, false
	}
	return MediaURL{
		Filename: filepath.Base(abs),
		MIME:     mime,
		URL:      "data:" + mime + ";base64," + base64.StdEncoding.EncodeToString(b),
		IsImage:  isImage,
	}, true
}

// SniffImage inspects the file header and reports the MIME type if path is a
// JPEG, PNG, or GIF image.
func SniffImage(path string) (string, bool) {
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

// IsPDF reports whether path starts with the %PDF magic header.
func IsPDF(path string) bool {
	f, err := os.Open(path)
	if err != nil {
		return false
	}
	defer func() { _ = f.Close() }()
	var buf [5]byte
	n, _ := io.ReadFull(f, buf[:])
	return bytes.HasPrefix(buf[:n], []byte("%PDF"))
}

// IsViewableImageMIME reports whether mime is supported by the vision model.
func IsViewableImageMIME(mime string) bool {
	switch strings.ToLower(mime) {
	case "image/jpeg", "image/png", "image/gif":
		return true
	default:
		return false
	}
}

// IsImageExt reports whether path has an image extension accepted by Telegram sendPhoto.
func IsImageExt(path string) bool {
	switch strings.ToLower(filepath.Ext(path)) {
	case ".jpg", ".jpeg", ".png", ".gif", ".webp":
		return true
	default:
		return false
	}
}

func relSlash(root, abs string) string {
	rel, err := filepath.Rel(root, abs)
	if err != nil {
		return filepath.ToSlash(abs)
	}
	return filepath.ToSlash(rel)
}

// readTextPrefix reads up to MaxReadTextBytes+1 bytes (the extra byte detects
// whether the file exceeds the cap without trusting stat size alone), trims
// any multi-byte UTF-8 rune split across the cap, and rejects binary payloads
// (NUL bytes or invalid UTF-8) so binary files never corrupt tool JSON.
func readTextPrefix(path string, size int64) (text string, truncated, ok bool) {
	f, err := os.Open(path)
	if err != nil {
		return "", false, false
	}
	defer func() { _ = f.Close() }()
	b, err := io.ReadAll(io.LimitReader(f, MaxReadTextBytes+1))
	if err != nil {
		return "", false, false
	}
	truncated = int64(len(b)) > MaxReadTextBytes || size > int64(len(b))
	if int64(len(b)) > MaxReadTextBytes {
		b = b[:MaxReadTextBytes]
	}
	b = trimUTF8(b)
	if !looksLikeText(b) {
		return "", false, false
	}
	return string(b), truncated, true
}

func looksLikeText(b []byte) bool {
	if len(b) == 0 {
		return true
	}
	sample := b[:min(len(b), 8192)]
	if bytes.IndexByte(sample, 0) >= 0 {
		return false
	}
	return utf8.Valid(sample)
}

func trimUTF8(b []byte) []byte {
	for i := 0; i < utf8.UTFMax && len(b) > 0 && !utf8.Valid(b); i++ {
		b = b[:len(b)-1]
	}
	return b
}
