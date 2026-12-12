package workspace_test

import (
	"bytes"
	"errors"
	"image"
	"image/color"
	"image/jpeg"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/Preetam/chandra/internal/workspace"
	"github.com/stretchr/testify/require"
)

func newTestFS(t *testing.T) (*workspace.FS, workspace.Layout) {
	t.Helper()
	layout := workspace.NewLayout(t.TempDir())
	require.NoError(t, layout.EnsureDirs())
	return workspace.New(layout), layout
}

func makeTestJPEG(t *testing.T) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, 2, 2))
	img.Set(0, 0, color.RGBA{R: 255, A: 255})
	var buf bytes.Buffer
	require.NoError(t, jpeg.Encode(&buf, img, nil))
	return buf.Bytes()
}

func TestResolveReadRejectsEscapesAndSymlinks(t *testing.T) {
	fs, layout := newTestFS(t)
	outside := filepath.Join(t.TempDir(), "secret.txt")
	require.NoError(t, os.WriteFile(outside, []byte("secret"), 0o600))
	require.NoError(t, os.Symlink(outside, filepath.Join(layout.Root, "link.txt")))
	require.NoError(t, os.WriteFile(filepath.Join(layout.Root, "ok.txt"), []byte("ok"), 0o600))

	_, err := fs.ResolveRead("../secret.txt")
	require.Error(t, err)
	_, err = fs.ResolveRead(outside)
	require.Error(t, err)
	_, err = fs.ResolveRead("link.txt")
	require.Error(t, err)
	_, err = fs.ResolveRead("notes")
	require.Error(t, err)

	got, err := fs.ResolveRead("ok.txt")
	require.NoError(t, err)
	require.Equal(t, filepath.Join(layout.Root, "ok.txt"), got)
}

func TestMarkdownListWriteEditAndProtectedPaths(t *testing.T) {
	fs, layout := newTestFS(t)
	require.NoError(t, os.WriteFile(layout.PersonaMD, []byte("be brief & direct"), 0o600))
	require.NoError(t, os.WriteFile(layout.MemoryMD, []byte("## Housing & budget\n- \"buy milk\"\n"), 0o600))

	got, err := fs.List("notes")
	require.NoError(t, err)
	require.Equal(t, "(empty)", got)

	_, err = fs.Write("notes/groceries.md", "# Groceries\n- milk\n")
	require.NoError(t, err)
	require.Equal(t, []string{"notes/groceries.md"}, fs.Notes())

	listing, err := fs.List("")
	require.NoError(t, err)
	require.Contains(t, listing, "MEMORY.md")
	require.Contains(t, listing, "PERSONA.md")
	require.Contains(t, listing, "notes/groceries.md")
	require.NotContains(t, listing, "state.json")

	_, err = fs.Edit("MEMORY.md", "## Housing & budget\n- \"buy milk\"\n", "## Housing & budget\n- \"bought milk\"\n")
	require.NoError(t, err)
	require.Equal(t, "## Housing & budget\n- \"bought milk\"\n", fs.LoadMemory())

	_, err = fs.Edit("notes/groceries.md", "", "- eggs\n")
	require.NoError(t, err)
	require.Equal(t, "# Groceries\n- milk\n- eggs\n", fs.Load("notes/groceries.md"))

	require.NoError(t, fs.EnsureDefaults())
	require.Equal(t, "be brief & direct", fs.LoadPersona())
}

func TestEditRejectsAmbiguousMissingAndProtectedPaths(t *testing.T) {
	fs, _ := newTestFS(t)
	_, err := fs.Write("notes/a.md", "- one\n- two\n")
	require.NoError(t, err)

	_, err = fs.Edit("notes/a.md", "missing", "x")
	require.Error(t, err)
	_, err = fs.Edit("notes/a.md", "- ", "* ")
	require.Error(t, err)
	_, err = fs.Edit("notes/a.md", "", "")
	require.Error(t, err)

	for _, bad := range []string{"state.json", "HEARTBEAT.md", "inbox/a.txt", "../escape.md"} {
		_, err = fs.Write(bad, "nope")
		require.Error(t, err, bad)
		_, err = fs.Edit(bad, "", "nope")
		require.Error(t, err, bad)
	}
}

func TestReadAndDataURLTextImagePDFAndBinary(t *testing.T) {
	fs, layout := newTestFS(t)
	require.NoError(t, os.WriteFile(filepath.Join(layout.Root, "note.txt"), []byte("hello"), 0o600))
	require.NoError(t, os.WriteFile(filepath.Join(layout.Root, "big.txt"), []byte(strings.Repeat("a", workspace.MaxReadTextBytes+100)), 0o600))
	require.NoError(t, os.WriteFile(filepath.Join(layout.Root, "blob.bin"), []byte{0, 1, 2, 3}, 0o600))
	require.NoError(t, os.WriteFile(filepath.Join(layout.Inbox, "1-pic.jpg"), makeTestJPEG(t), 0o600))
	require.NoError(t, os.WriteFile(filepath.Join(layout.Inbox, "2-doc.pdf"), []byte("%PDF-1.4\n%%EOF"), 0o600))

	res, err := fs.Read("note.txt")
	require.NoError(t, err)
	require.Equal(t, "hello", res.Text)
	require.Nil(t, res.Viewed)

	big, err := fs.Read("big.txt")
	require.NoError(t, err)
	require.Contains(t, big.Text, "truncated")

	bin, err := fs.Read("blob.bin")
	require.NoError(t, err)
	require.Contains(t, bin.Text, "not text")

	pic, err := fs.Read("inbox/1-pic.jpg")
	require.NoError(t, err)
	require.NotNil(t, pic.Viewed)
	require.Equal(t, "image/jpeg", pic.Viewed.MIME)

	imgURL, ok := fs.DataURL("inbox/1-pic.jpg")
	require.True(t, ok)
	require.True(t, imgURL.IsImage)
	require.True(t, strings.HasPrefix(imgURL.URL, "data:image/jpeg;base64,"))

	pdf, err := fs.Read("inbox/2-doc.pdf")
	require.NoError(t, err)
	require.NotNil(t, pdf.Viewed)
	require.Equal(t, "application/pdf", pdf.Viewed.MIME)

	pdfURL, ok := fs.DataURL("inbox/2-doc.pdf")
	require.True(t, ok)
	require.False(t, pdfURL.IsImage)
	require.True(t, strings.HasPrefix(pdfURL.URL, "data:application/pdf;base64,"))
}

func TestBackupFileDailyDedupPruningAndEmptySkip(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "backups")
	src := filepath.Join(t.TempDir(), "MEMORY.md")
	now := time.Date(2026, time.October, 15, 2, 30, 0, 0, time.UTC)

	wrote, err := workspace.BackupFile(src, dir, "MEMORY", now, 2)
	require.NoError(t, err)
	require.False(t, wrote)
	_, statErr := os.Stat(dir)
	require.True(t, errors.Is(statErr, os.ErrNotExist))

	require.NoError(t, os.WriteFile(src, []byte("v1"), 0o600))
	wrote, err = workspace.BackupFile(src, dir, "MEMORY", now, 2)
	require.NoError(t, err)
	require.True(t, wrote)

	wrote, err = workspace.BackupFile(src, dir, "MEMORY", now.Add(time.Hour), 2)
	require.NoError(t, err)
	require.False(t, wrote)

	_, err = workspace.BackupFile(src, dir, "MEMORY", now.AddDate(0, 0, 1), 2)
	require.NoError(t, err)
	_, err = workspace.BackupFile(src, dir, "MEMORY", now.AddDate(0, 0, 2), 2)
	require.NoError(t, err)

	entries, err := os.ReadDir(dir)
	require.NoError(t, err)
	require.Len(t, entries, 2)
	require.Equal(t, "MEMORY-2026-10-16.md", entries[0].Name())
	require.Equal(t, "MEMORY-2026-10-17.md", entries[1].Name())
}

func TestInboundNameAndJSONRoundTrip(t *testing.T) {
	require.Equal(t, "4-secret.txt", workspace.InboundName(4, "../secret.txt"))
	path := filepath.Join(t.TempDir(), "state.json")

	type sample struct {
		Offset int64 `json:"offset"`
	}
	found, err := workspace.LoadJSON(path, &sample{})
	require.NoError(t, err)
	require.False(t, found)

	require.NoError(t, workspace.SaveJSON(path, sample{Offset: 42}))
	var got sample
	found, err = workspace.LoadJSON(path, &got)
	require.NoError(t, err)
	require.True(t, found)
	require.Equal(t, int64(42), got.Offset)
}

func TestDeleteArchivesNoteAndProtectsStandingFiles(t *testing.T) {
	layout := workspace.NewLayout(t.TempDir())
	require.NoError(t, layout.EnsureDirs())
	ws := workspace.New(layout)

	_, err := ws.Write("notes/trip.md", "flight info")
	require.NoError(t, err)
	_, err = ws.Delete("MEMORY.md")
	require.Error(t, err)

	msg, err := ws.Delete("notes/trip.md")
	require.NoError(t, err)
	require.Equal(t, "Deleted notes/trip.md.", msg)
	require.Empty(t, ws.Notes())

	archived, err := os.ReadDir(layout.DeletedBackups)
	require.NoError(t, err)
	require.Len(t, archived, 1)
	b, err := os.ReadFile(filepath.Join(layout.DeletedBackups, archived[0].Name()))
	require.NoError(t, err)
	require.Equal(t, "flight info", string(b))
}
