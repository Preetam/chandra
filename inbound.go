package main

import (
	"context"
	"errors"
	"log/slog"
	"os"
	"path"
	"path/filepath"
	"strings"
	"time"

	"github.com/Preetam/chandra/internal/agent"
	"github.com/Preetam/chandra/internal/telegram"
	"github.com/Preetam/chandra/internal/workspace"
)

var (
	errImageTooLarge = errors.New("image is too large")
	errPhotoTooLarge = errors.New("photo is too large")
	errFileTooLarge  = errors.New("file is too large")
	errUnheard       = errors.New("voice note was not heard")
)

// transcriber converts Telegram voice notes into text.
type transcriber interface {
	Transcribe(ctx context.Context, audio []byte, format string) (string, error)
}

type savedFile struct {
	Rel  string
	Name string
	MIME string
	Size int64
}

type inboundInput struct {
	Text  string
	Voice bool
	File  savedFile
}

// ingestBatch downloads and normalizes every update in a coalesced burst.
// Individual attachment errors (such as an oversized photo in a multi-photo
// album) are reported to the user without discarding the other valid messages
// in the same batch.
func (a *app) ingestBatch(ctx context.Context, chatID int64, batch []telegram.Update) ([]agent.Message, bool) {
	msgs := make([]agent.Message, 0, len(batch))
	for _, u := range batch {
		in, err := a.ingestInbound(ctx, u.Message)
		if err != nil {
			a.sendInboundError(chatID, err)
			continue
		}
		if strings.TrimSpace(in.Text) == "" && in.File.Rel == "" {
			continue
		}
		msgs = append(msgs, buildUserMsg(u.Message, in))
	}
	return msgs, len(msgs) > 0
}

func (a *app) ingestInbound(ctx context.Context, msg *telegram.Message) (inboundInput, error) {
	caption := strings.TrimSpace(telegram.Text(msg))
	att := telegram.ClassifyAttachment(msg, workspace.MaxImageBytes)
	switch att.Kind {
	case telegram.AttachmentNone:
		return inboundInput{Text: caption}, nil
	case telegram.AttachmentVoice:
		text, err := a.transcribeVoice(ctx, msg, att, caption)
		return inboundInput{Text: text, Voice: true}, err
	case telegram.AttachmentPhoto, telegram.AttachmentImageDoc:
		saved, err := a.saveInboundFile(ctx, msg, att, workspace.MaxImageBytes)
		return inboundInput{Text: caption, File: saved}, err
	default:
		saved, err := a.saveInboundFile(ctx, msg, att, workspace.MaxOutboundBytes)
		return inboundInput{Text: caption, File: saved}, err
	}
}

func (a *app) transcribeVoice(ctx context.Context, msg *telegram.Message, att telegram.InboundAttachment, caption string) (string, error) {
	if a.speech == nil {
		return "", errUnheard
	}
	if att.Size > workspace.MaxOutboundBytes {
		return "", errFileTooLarge
	}
	dest, err := a.downloadToInbox(ctx, msg, att, workspace.MaxOutboundBytes)
	if err != nil {
		return "", err
	}
	defer func() { _ = os.Remove(dest) }()

	audio, err := os.ReadFile(dest)
	if err != nil {
		return "", err
	}
	transcript, err := a.speech.Transcribe(ctx, audio, "ogg")
	if err != nil {
		slog.Error("transcribe voice", "err", err.Error())
		return "", errUnheard
	}
	transcript = strings.TrimSpace(transcript)
	if transcript == "" {
		return "", errUnheard
	}
	if caption == "" {
		return transcript, nil
	}
	return caption + "\n" + transcript, nil
}

func (a *app) saveInboundFile(ctx context.Context, msg *telegram.Message, att telegram.InboundAttachment, limit int64) (savedFile, error) {
	if err := validateInboundSize(att, limit); err != nil {
		return savedFile{}, err
	}
	dest, err := a.downloadToInbox(ctx, msg, att, limit)
	if err != nil {
		return savedFile{}, mapDownloadSizeErr(att, err)
	}
	return buildSavedFile(dest, inboxDir(msg.Chat.ID), att), nil
}

func validateInboundSize(att telegram.InboundAttachment, limit int64) error {
	if att.TooBig {
		return errPhotoTooLarge
	}
	if att.Size > workspace.MaxOutboundBytes {
		return errFileTooLarge
	}
	if att.Kind == telegram.AttachmentImageDoc && att.Size > limit {
		return errImageTooLarge
	}
	return nil
}

func mapDownloadSizeErr(att telegram.InboundAttachment, err error) error {
	if err.Error() != "file is too large" {
		return err
	}
	switch att.Kind {
	case telegram.AttachmentImageDoc:
		return errImageTooLarge
	case telegram.AttachmentPhoto:
		return errPhotoTooLarge
	default:
		return errFileTooLarge
	}
}

// inboxDir is where a chat's attachments are saved, relative to the data
// directory: the shared inbox/ for a group, and the sender's private inbox for
// a 1:1 chat, so the group cannot open what was sent privately.
func inboxDir(chatID int64) string {
	return path.Join(workspace.PrivateDir(chatID), "inbox")
}

func (a *app) downloadToInbox(ctx context.Context, msg *telegram.Message, att telegram.InboundAttachment, limit int64) (string, error) {
	dir := filepath.Join(a.layout.Root, filepath.FromSlash(inboxDir(msg.Chat.ID)))
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}

	dest := filepath.Join(dir, workspace.InboundName(msg.MessageID, att.Name))
	if err := a.bot.DownloadFile(ctx, att.FileID, dest, limit); err != nil {
		return "", err
	}
	return dest, nil
}

func buildSavedFile(dest, dir string, att telegram.InboundAttachment) savedFile {
	name := filepath.Base(dest)
	saved := savedFile{Rel: path.Join(dir, name), Name: name}
	if fi, err := os.Stat(dest); err == nil {
		saved.Size = fi.Size()
	}
	if mime, ok := workspace.SniffImage(dest); ok {
		saved.MIME = mime
		return saved
	}
	if !strings.HasPrefix(strings.ToLower(att.MimeType), "image/") {
		saved.MIME = att.MimeType
	}
	return saved
}

func buildUserMsg(m *telegram.Message, in inboundInput) agent.Message {
	msg := agent.Message{
		Role:       agent.RoleUser,
		Content:    in.Text,
		Voice:      in.Voice,
		Sender:     telegram.SenderLabel(m),
		ChatID:     m.Chat.ID,
		MessageID:  m.MessageID,
		Time:       time.Unix(m.Date, 0).In(agent.LoadTimezone()).Format(time.RFC3339),
		AttachRel:  in.File.Rel,
		AttachMIME: in.File.MIME,
		AttachName: in.File.Name,
		AttachSize: in.File.Size,
	}
	if workspace.IsViewableImageMIME(in.File.MIME) {
		msg.ImageRel = in.File.Rel
	}
	if m.From != nil {
		msg.SenderID = m.From.ID
	}
	if id, sender, quote, ok := telegram.ReplyQuote(m, replyQuoteRunes); ok {
		msg.ReplyToID = id
		msg.ReplyToSender = sender
		msg.ReplyToText = quote
	}
	return msg
}

func (a *app) sendInboundError(chatID int64, err error) {
	switch {
	case errors.Is(err, context.Canceled):
		_ = a.bot.SendMessage(chatID, "Cancelled.")
	case errors.Is(err, errImageTooLarge):
		_ = a.bot.SendMessage(chatID, "That image is too large. Send it as a photo instead of a file.")
	case errors.Is(err, errPhotoTooLarge):
		_ = a.bot.SendMessage(chatID, "That photo is too large for me to view.")
	case errors.Is(err, errFileTooLarge):
		_ = a.bot.SendMessage(chatID, "That file is too large.")
	case errors.Is(err, errUnheard):
		_ = a.bot.SendMessage(chatID, "I couldn't hear that voice note.")
	default:
		slog.Error("save attachment", "err", err.Error())
		_ = a.bot.SendMessage(chatID, "I couldn't save that file.")
	}
}
