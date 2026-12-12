package telegram

import (
	"html"
	"regexp"
	"strconv"
	"strings"
	"unicode/utf8"
)

var (
	reHeading = regexp.MustCompile(`^#{1,6}\s+(.+)$`)
	reBold2   = regexp.MustCompile(`\*\*([^*\n]+?)\*\*`)
	reBold    = regexp.MustCompile(`(^|[^\pL\pN*])\*([^*\n]+?)\*`)
	reItalic  = regexp.MustCompile(`(^|[^\pL\pN_])_([^_\n]+?)_`)
	reMention = regexp.MustCompile(`\[\[([^\[\]|\n]+)\|([1-9][0-9]{0,18})\]\]`)
)

// FormatHTML renders lightweight markdown (*bold*, **bold**, _italic_, headings)
// and [[Name|user_id]] mentions into Telegram-safe HTML.
//
// Mentions are extracted into NUL-delimited placeholders before escaping and
// regex substitution so underscores or asterisks inside a display name cannot
// corrupt the generated <a href="tg://user?id=..."> tag, and the tag's own
// angle brackets are not escaped by html.EscapeString.
func FormatHTML(s string) string {
	s, mentions := holdMentions(s)
	lines := strings.Split(s, "\n")
	for i, line := range lines {
		lines[i] = formatHTMLLine(line)
	}
	out := strings.Join(lines, "\n")
	for i, mention := range mentions {
		out = strings.ReplaceAll(out, mentionToken(i), mention)
	}
	return out
}

func formatHTMLLine(line string) string {
	heading := false
	if m := reHeading.FindStringSubmatch(line); m != nil {
		line = m[1]
		heading = true
	}
	line = html.EscapeString(line)
	line = reBold2.ReplaceAllString(line, `<b>$1</b>`)
	line = reBold.ReplaceAllString(line, `$1<b>$2</b>`)
	line = reItalic.ReplaceAllString(line, `$1<i>$2</i>`)
	if heading && !strings.Contains(line, "<b>") {
		line = "<b>" + line + "</b>"
	}
	return line
}

// PlainText strips [[Name|user_id]] syntax down to plain display names for
// fallback delivery when Telegram rejects HTML formatting.
func PlainText(s string) string {
	return reMention.ReplaceAllStringFunc(s, func(m string) string {
		sub := reMention.FindStringSubmatch(m)
		if name := strings.TrimSpace(sub[1]); name != "" {
			return name
		}
		return m
	})
}

// SplitText splits s into chunks of at most limit bytes on UTF-8 rune
// boundaries, preferring newline or word breaks. It returns nil for [[no response]].
func SplitText(s string, limit int) []string {
	if IsNoResponse(s) {
		return nil
	}
	if strings.TrimSpace(s) == "" {
		return []string{"(No response)"}
	}
	if limit < 1 {
		limit = SplitLen
	}
	var parts []string
	for len(s) > 0 {
		if len(s) <= limit {
			parts = append(parts, s)
			break
		}
		cut := findSplitPoint(s, limit)
		part := strings.TrimRight(s[:cut], "\n")
		if part == "" {
			part = s[:cut]
		}
		parts = append(parts, part)
		s = strings.TrimLeft(s[cut:], "\n")
	}
	return parts
}

func findSplitPoint(s string, limit int) int {
	cut := limit
	for cut > 0 && !utf8.RuneStart(s[cut]) {
		cut--
	}
	if cut == 0 {
		cut = limit
	}
	window := s[:cut]
	if i := strings.LastIndex(window, "\n"); i >= limit/2 {
		return i + 1
	}
	if i := strings.LastIndex(window, " "); i >= limit/2 {
		return i + 1
	}
	return cut
}

// IsNoResponse reports whether s is the sentinel suppressing Telegram output.
func IsNoResponse(s string) bool {
	return strings.EqualFold(strings.TrimSpace(s), "[[no response]]")
}

// SafeError returns a generic user-facing message without leaking internal errors.
func SafeError(err error) string {
	if err == nil {
		return "Unknown error."
	}
	return "Something went wrong. Try again in a moment."
}

func holdMentions(s string) (string, []string) {
	var mentions []string
	out := reMention.ReplaceAllStringFunc(s, func(m string) string {
		sub := reMention.FindStringSubmatch(m)
		name := strings.TrimSpace(sub[1])
		if name == "" {
			return m
		}
		mentions = append(mentions, `<a href="tg://user?id=`+sub[2]+`">`+html.EscapeString(name)+`</a>`)
		return mentionToken(len(mentions) - 1)
	})
	return out, mentions
}

func mentionToken(i int) string {
	return "\x00M" + strconv.Itoa(i) + "\x00"
}

func parseFailed(err error) bool {
	if err == nil {
		return false
	}
	msg := strings.ToLower(err.Error())
	return strings.Contains(msg, "can't parse") || strings.Contains(msg, "parse entities")
}

func replyFailed(err error) bool {
	if err == nil {
		return false
	}
	msg := strings.ToLower(err.Error())
	return strings.Contains(msg, "not found") && strings.Contains(msg, "repl")
}
