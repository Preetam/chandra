package telegram_test

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path"
	"path/filepath"
	"strings"
	"testing"

	"github.com/Preetam/chandra/internal/telegram"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestFormatHTMLAndPlainText(t *testing.T) {
	in := "# Plan\nTell [[Alex|8812]] *now* about _milk_ & **eggs**."
	got := telegram.FormatHTML(in)
	require.Contains(t, got, "<b>Plan</b>")
	require.Contains(t, got, `<a href="tg://user?id=8812">Alex</a>`)
	require.Contains(t, got, "<b>now</b>")
	require.Contains(t, got, "<i>milk</i>")
	require.Contains(t, got, "&amp;")
	require.Contains(t, got, "<b>eggs</b>")
	require.Equal(t, "Ping Alex now", telegram.PlainText("Ping [[Alex|8812]] now"))
}

func TestSplitTextBoundariesAndSentinel(t *testing.T) {
	require.Nil(t, telegram.SplitText("[[no response]]", 100))
	require.Equal(t, []string{"(No response)"}, telegram.SplitText("   ", 100))

	parts := telegram.SplitText("alpha beta\ngamma delta", 12)
	require.Equal(t, []string{"alpha beta", "gamma delta"}, parts)
}

func TestSendMessageFallsBackToPlainAndDropsDeletedReply(t *testing.T) {
	var modes []string
	var replied []bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		require.NoError(t, json.NewDecoder(r.Body).Decode(&body))
		modes = append(modes, fmt.Sprint(body["parse_mode"]))
		_, hasReply := body["reply_parameters"]
		replied = append(replied, hasReply)
		switch {
		case body["parse_mode"] == "HTML":
			_, _ = fmt.Fprint(w, `{"ok":false,"description":"Bad Request: can't parse entities"}`)
		case hasReply:
			_, _ = fmt.Fprint(w, `{"ok":false,"description":"Bad Request: message to be replied not found"}`)
		default:
			_, _ = fmt.Fprint(w, `{"ok":true}`)
		}
	}))
	t.Cleanup(srv.Close)

	bot := &telegram.Bot{Token: "tok", BaseURL: srv.URL}
	require.NoError(t, bot.SendReply(1, "Hello *world*", 10))
	require.Equal(t, []string{"HTML", "<nil>", "HTML", "<nil>"}, modes)
	require.Equal(t, []bool{true, true, false, false}, replied)
}

func TestDraftAndEphemeralMessages(t *testing.T) {
	type call struct {
		method string
		body   map[string]any
	}

	var calls []call
	result := `{"message_id":0,"ephemeral_message_id":42}`
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		require.NoError(t, json.NewDecoder(r.Body).Decode(&body))
		calls = append(calls, call{method: path.Base(r.URL.Path), body: body})

		_, _ = fmt.Fprintf(w, `{"ok":true,"result":%s}`, result)
	}))
	t.Cleanup(srv.Close)

	bot := &telegram.Bot{Token: "tok", BaseURL: srv.URL}

	t.Run("a thinking draft is a rich message under its draft id", func(t *testing.T) {
		calls = nil
		require.NoError(t, bot.SendThinkingDraft(7, 1, "<tg-thinking>Thinking…</tg-thinking>"))

		require.Len(t, calls, 1)
		assert.Equal(t, "sendRichMessageDraft", calls[0].method)
		assert.Equal(t, map[string]any{
			"chat_id": 7.0, "draft_id": 1.0,
			"rich_message": map[string]any{"html": "<tg-thinking>Thinking…</tg-thinking>"},
		}, calls[0].body)
	})

	t.Run("an ephemeral message is addressed to one user and can be edited and deleted", func(t *testing.T) {
		calls = nil
		id, err := bot.SendEphemeral(-100, 7, "Looking it up.")
		require.NoError(t, err)
		require.Equal(t, 42, id)
		require.NoError(t, bot.EditEphemeral(-100, 7, id, "Found it."))
		require.NoError(t, bot.DeleteEphemeral(-100, 7, id))

		require.Len(t, calls, 3)
		assert.Equal(t, "sendRichMessage", calls[0].method)
		assert.Equal(t, map[string]any{
			"chat_id": -100.0, "rich_message": map[string]any{"html": "Looking it up."},
			"ephemeral_message_parameters": map[string]any{"receiver_user_id": 7.0},
		}, calls[0].body)
		assert.Equal(t, "editEphemeralMessageText", calls[1].method)
		assert.Equal(t, map[string]any{"chat_id": -100.0, "receiver_user_id": 7.0, "ephemeral_message_id": 42.0, "rich_message": map[string]any{"html": "Found it."}}, calls[1].body)
		assert.Equal(t, "deleteEphemeralMessage", calls[2].method)
		assert.Equal(t, map[string]any{"chat_id": -100.0, "receiver_user_id": 7.0, "ephemeral_message_id": 42.0}, calls[2].body)
	})

	// Without the id the message could never be edited or removed.
	t.Run("an ephemeral message that comes back without an id is an error", func(t *testing.T) {
		result = `{"message_id":5}`
		_, err := bot.SendEphemeral(-100, 7, "Looking it up.")
		assert.Error(t, err)
	})
}

func TestDownloadFileRedactsTokenAndEnforcesLimit(t *testing.T) {
	const token = "secret-token"
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Query().Get("file_id") == "bad" {
			_, _ = fmt.Fprintf(w, `{"ok":false,"description":"nope %s"}`, token)
			return
		}
		if strings.Contains(r.URL.Path, "/getFile") {
			_, _ = fmt.Fprint(w, `{"ok":true,"result":{"file_path":"documents/note.txt","file_size":4}}`)
			return
		}
		_, _ = w.Write([]byte("note"))
	}))
	t.Cleanup(srv.Close)

	bot := &telegram.Bot{Token: token, BaseURL: srv.URL}
	dest := filepath.Join(t.TempDir(), "out")
	require.NoError(t, bot.DownloadFile(context.Background(), "fid", dest, 100))
	body, err := os.ReadFile(dest)
	require.NoError(t, err)
	require.Equal(t, "note", string(body))

	err = bot.DownloadFile(context.Background(), "bad", filepath.Join(t.TempDir(), "nope"), 100)
	require.Error(t, err)
	require.NotContains(t, err.Error(), token)
}

func TestClassifyAttachmentAndCommands(t *testing.T) {
	require.Equal(t, "cancel", telegram.Command("/Cancel@ChandraBot now"))
	require.Equal(t, "", telegram.Command("hello"))

	voice := telegram.ClassifyAttachment(&telegram.Message{Voice: &telegram.Voice{FileID: "v1", FileSize: 100}}, 1000)
	require.Equal(t, telegram.AttachmentVoice, voice.Kind)
	require.Equal(t, "voice.ogg", voice.Name)

	imgDoc := telegram.ClassifyAttachment(&telegram.Message{Document: &telegram.Document{FileID: "d1", FileName: "pic.PNG"}}, 1000)
	require.Equal(t, telegram.AttachmentImageDoc, imgDoc.Kind)

	pdfDoc := telegram.ClassifyAttachment(&telegram.Message{Document: &telegram.Document{FileID: "d2", FileName: "lab.pdf", MimeType: "application/pdf"}}, 1000)
	require.Equal(t, telegram.AttachmentFile, pdfDoc.Kind)

	photo := telegram.ClassifyAttachment(&telegram.Message{
		Photo: []telegram.PhotoSize{
			{FileID: "small", FileSize: 100},
			{FileID: "best", FileSize: 800},
			{FileID: "huge", FileSize: 2000},
		},
	}, 1000)
	require.Equal(t, telegram.AttachmentPhoto, photo.Kind)
	require.Equal(t, "best", photo.FileID)

	tooBig := telegram.ClassifyAttachment(&telegram.Message{Photo: []telegram.PhotoSize{{FileID: "huge", FileSize: 2000}}}, 1000)
	require.Equal(t, telegram.AttachmentPhoto, tooBig.Kind)
	require.True(t, tooBig.TooBig)
}
