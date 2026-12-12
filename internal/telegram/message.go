package telegram

import (
	"path/filepath"
	"strings"
)

// Update is one Telegram polling event.
type Update struct {
	UpdateID int64    `json:"update_id"`
	Message  *Message `json:"message"`
}

// Message is one inbound Telegram message.
type Message struct {
	MessageID      int         `json:"message_id"`
	Chat           Chat        `json:"chat"`
	From           *User       `json:"from,omitempty"`
	Date           int64       `json:"date"`
	Text           string      `json:"text"`
	Caption        string      `json:"caption,omitempty"`
	Photo          []PhotoSize `json:"photo,omitempty"`
	Document       *Document   `json:"document,omitempty"`
	Voice          *Voice      `json:"voice,omitempty"`
	ReplyToMessage *Message    `json:"reply_to_message,omitempty"`
}

// Voice is a Telegram voice note (Ogg/Opus).
type Voice struct {
	FileID   string `json:"file_id"`
	Duration int    `json:"duration,omitempty"`
	MimeType string `json:"mime_type,omitempty"`
	FileSize int64  `json:"file_size,omitempty"`
}

// PhotoSize is one resolution variant of an inbound Telegram photo.
type PhotoSize struct {
	FileID   string `json:"file_id"`
	FileSize int64  `json:"file_size,omitempty"`
	Width    int    `json:"width,omitempty"`
	Height   int    `json:"height,omitempty"`
}

// Document is an inbound Telegram file attachment.
type Document struct {
	FileID   string `json:"file_id"`
	FileName string `json:"file_name,omitempty"`
	MimeType string `json:"mime_type,omitempty"`
	FileSize int64  `json:"file_size,omitempty"`
}

// User identifies a Telegram account.
type User struct {
	ID        int64  `json:"id"`
	FirstName string `json:"first_name"`
	LastName  string `json:"last_name"`
	Username  string `json:"username"`
}

// Chat identifies a Telegram private or group conversation.
type Chat struct {
	ID   int64  `json:"id"`
	Type string `json:"type"`
}

// AttachmentKind distinguishes inbound Telegram media types cleanly so callers
// can dispatch in one switch instead of nesting document/photo/voice checks.
type AttachmentKind int

const (
	// AttachmentNone indicates a text-only message.
	AttachmentNone AttachmentKind = iota
	// AttachmentVoice indicates an Ogg/Opus voice note.
	AttachmentVoice
	// AttachmentPhoto indicates a compressed Telegram photo array.
	AttachmentPhoto
	// AttachmentImageDoc indicates an uncompressed image sent as a document.
	AttachmentImageDoc
	// AttachmentFile indicates any other document (PDF, CSV, text, etc.).
	AttachmentFile
)

// InboundAttachment describes the single primary attachment on a Message.
type InboundAttachment struct {
	Kind     AttachmentKind
	FileID   string
	Name     string
	MimeType string
	Size     int64
	TooBig   bool
}

// ClassifyAttachment inspects msg and returns its normalized attachment, using
// maxImageBytes to select the largest downloadable photo variant.
func ClassifyAttachment(msg *Message, maxImageBytes int64) InboundAttachment {
	if msg == nil {
		return InboundAttachment{}
	}
	if msg.Voice != nil && msg.Voice.FileID != "" {
		return InboundAttachment{
			Kind:     AttachmentVoice,
			FileID:   msg.Voice.FileID,
			Name:     "voice.ogg",
			MimeType: msg.Voice.MimeType,
			Size:     msg.Voice.FileSize,
		}
	}
	if msg.Document != nil && msg.Document.FileID != "" {
		return classifyDocument(msg.Document)
	}
	return classifyPhoto(msg.Photo, maxImageBytes)
}

func classifyDocument(doc *Document) InboundAttachment {
	name := doc.FileName
	if name == "" {
		name = "file"
	}
	kind := AttachmentFile
	if documentLooksLikeImage(doc) {
		kind = AttachmentImageDoc
	}
	return InboundAttachment{
		Kind:     kind,
		FileID:   doc.FileID,
		Name:     name,
		MimeType: doc.MimeType,
		Size:     doc.FileSize,
	}
}

func classifyPhoto(sizes []PhotoSize, maxImageBytes int64) InboundAttachment {
	if len(sizes) == 0 {
		return InboundAttachment{}
	}
	if p, ok := PickPhoto(sizes, maxImageBytes); ok {
		return InboundAttachment{
			Kind:   AttachmentPhoto,
			FileID: p.FileID,
			Name:   "photo.jpg",
			Size:   p.FileSize,
		}
	}
	for _, p := range sizes {
		if p.FileID != "" {
			return InboundAttachment{Kind: AttachmentPhoto, TooBig: true}
		}
	}
	return InboundAttachment{}
}

// PickPhoto chooses the largest Telegram photo variant within maxBytes.
// Telegram returns an ascending array of thumbnails for each uploaded photo;
// some variants omit FileSize (0), so we prefer the largest explicitly sized
// variant that fits and fall back to an unsized variant (which DownloadFile
// still bounds during streaming) only when no sized variant fits.
func PickPhoto(sizes []PhotoSize, maxBytes int64) (PhotoSize, bool) {
	var best, unknown PhotoSize
	foundBest, foundUnknown := false, false
	for _, p := range sizes {
		if p.FileID == "" {
			continue
		}
		if p.FileSize <= 0 {
			unknown, foundUnknown = p, true
			continue
		}
		if p.FileSize <= maxBytes && (!foundBest || p.FileSize >= best.FileSize) {
			best, foundBest = p, true
		}
	}
	if foundBest {
		return best, true
	}
	return unknown, foundUnknown
}

func documentLooksLikeImage(d *Document) bool {
	if d == nil {
		return false
	}
	switch strings.ToLower(strings.TrimSpace(d.MimeType)) {
	case "image/jpeg", "image/jpg", "image/pjpeg", "image/png", "image/gif":
		return true
	}
	switch strings.ToLower(filepath.Ext(d.FileName)) {
	case ".jpg", ".jpeg", ".png", ".gif":
		return true
	}
	return false
}

// Text returns the primary text or caption of msg.
func Text(m *Message) string {
	if m == nil {
		return ""
	}
	if strings.TrimSpace(m.Text) != "" {
		return m.Text
	}
	return m.Caption
}

// Command extracts a lowercase slash command name (stripping any @BotName suffix).
func Command(text string) string {
	text = strings.TrimSpace(text)
	if !strings.HasPrefix(text, "/") {
		return ""
	}
	fields := strings.Fields(text)
	if len(fields) == 0 {
		return ""
	}
	name := strings.TrimPrefix(fields[0], "/")
	if i := strings.IndexByte(name, '@'); i >= 0 {
		name = name[:i]
	}
	return strings.ToLower(name)
}

// SenderLabel returns the best human-readable label for m.From.
func SenderLabel(m *Message) string {
	if m == nil || m.From == nil {
		return "user"
	}
	if m.From.Username != "" {
		return m.From.Username
	}
	s := m.From.FirstName
	if m.From.LastName != "" {
		s += " " + m.From.LastName
	}
	if s == "" {
		return "user"
	}
	return s
}

// ReplyQuote extracts the quoted message's id, sender, and truncated text.
func ReplyQuote(m *Message, maxRunes int) (id int, sender, text string, ok bool) {
	if m == nil || m.ReplyToMessage == nil || m.ReplyToMessage.MessageID == 0 {
		return 0, "", "", false
	}
	parent := m.ReplyToMessage
	return parent.MessageID, SenderLabel(parent), trimRunes(Text(parent), maxRunes), true
}

func trimRunes(s string, limit int) string {
	s = strings.TrimSpace(s)
	r := []rune(s)
	if limit <= 0 || len(r) <= limit {
		return s
	}
	return strings.TrimSpace(string(r[:limit])) + "…"
}
