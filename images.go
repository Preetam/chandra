package main

import (
	"encoding/base64"
	"fmt"
	"image"
	_ "image/gif"
	_ "image/jpeg"
	_ "image/png"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

const imageAttachWindow = 6

func pickPhoto(sizes []PhotoSize) (PhotoSize, bool) {
	var unknown PhotoSize
	var best PhotoSize
	foundUnknown := false
	found := false
	for _, p := range sizes {
		if p.FileID == "" {
			continue
		}
		if p.FileSize <= 0 {
			unknown = p
			foundUnknown = true
			continue
		}
		if p.FileSize > maxImageBytes {
			continue
		}
		if !found || p.FileSize >= best.FileSize {
			best = p
			found = true
		}
	}
	if found {
		return best, true
	}
	if foundUnknown {
		return unknown, true
	}
	return PhotoSize{}, false
}

func documentLooksLikeImage(d *Document) bool {
	if d == nil {
		return false
	}
	switch strings.ToLower(strings.TrimSpace(d.MimeType)) {
	case "image/jpeg", "image/jpg", "image/pjpeg", "image/png", "image/gif":
		return true
	}
	switch strings.ToLower(extOf(d.FileName)) {
	case ".jpg", ".jpeg", ".png", ".gif":
		return true
	}
	return false
}

func extOf(name string) string {
	i := strings.LastIndex(name, ".")
	if i < 0 {
		return ""
	}
	return name[i:]
}

// visionMIME reports the image type when path is a JPEG, PNG, or GIF within maxImageBytes.
func visionMIME(path string) (string, error) {
	fi, err := os.Stat(path)
	if err != nil {
		return "", err
	}
	if fi.Size() == 0 || fi.Size() > maxImageBytes {
		return "", fmt.Errorf("image is too large")
	}
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer func() { _ = f.Close() }()
	_, format, err := image.DecodeConfig(f)
	if err != nil {
		return "", err
	}
	switch format {
	case "jpeg":
		return "image/jpeg", nil
	case "png":
		return "image/png", nil
	case "gif":
		return "image/gif", nil
	default:
		return "", fmt.Errorf("unsupported image")
	}
}

// imageRelOf is the inbox path to show the model. Messages saved before image
// support still name the file in the text: "Attached file saved at inbox/1-photo.jpg."
func imageRelOf(m Msg) string {
	if m.ImageRel != "" {
		return m.ImageRel
	}
	if m.AttachRel != "" {
		return m.AttachRel
	}
	_, rel, ok := splitLegacyAttachment(m.Content)
	if ok {
		return rel
	}
	return ""
}

func splitLegacyAttachment(content string) (caption, rel string, ok bool) {
	const marker = "Attached file saved at "
	i := strings.LastIndex(content, marker)
	if i < 0 {
		return "", "", false
	}
	rel = content[i+len(marker):]
	if n := strings.IndexAny(rel, "\n\r"); n >= 0 {
		rel = rel[:n]
	}
	rel = strings.TrimSpace(strings.TrimRight(rel, "."))
	if !strings.HasPrefix(rel, "inbox/") || strings.Contains(rel, "..") || strings.Contains(rel, `\`) {
		return "", "", false
	}
	return strings.TrimSpace(content[:i]), rel, true
}

func isViewableImageMIME(mime string) bool {
	switch strings.ToLower(mime) {
	case "image/jpeg", "image/png", "image/gif":
		return true
	default:
		return false
	}
}

// attachmentLabel is the name, mime, and size shown on an <attachment> tag.
// Size is read from disk when the message did not store it.
func attachmentLabel(m Msg, root, rel string) (name, mime, size string) {
	name = m.AttachName
	if name == "" {
		name = filepath.Base(rel)
	}
	if name == "." || name == "/" {
		name = ""
	}
	mime = m.AttachMIME
	if m.AttachSize > 0 {
		size = strconv.FormatInt(m.AttachSize, 10)
		return name, mime, size
	}
	if root == "" {
		return name, mime, ""
	}
	abs, err := resolveDataFile(root, rel)
	if err != nil {
		return name, mime, ""
	}
	fi, err := os.Stat(abs)
	if err != nil {
		return name, mime, ""
	}
	return name, mime, strconv.FormatInt(fi.Size(), 10)
}

func imageDataURL(root, rel string) (string, bool) {
	abs, err := resolveDataFile(root, rel)
	if err != nil {
		return "", false
	}
	mime, err := visionMIME(abs)
	if err != nil {
		return "", false
	}
	b, err := os.ReadFile(abs)
	if err != nil || int64(len(b)) > maxImageBytes {
		return "", false
	}
	return "data:" + mime + ";base64," + base64.StdEncoding.EncodeToString(b), true
}
