package main

import (
	"encoding/base64"
	"fmt"
	"image"
	_ "image/gif"
	_ "image/jpeg"
	_ "image/png"
	"os"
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
	defer f.Close()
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
