# Chandra

Chandra is a private Telegram assistant written in Go, built to run as a chief of staff for one person or a small household. It compiles to a single binary, stores everything on disk as plain markdown and JSON, and talks to OpenRouter for chat, vision, web search, and voice transcription.

Most chat bots are stateless or bury memory inside a vector database you cannot read. Chandra takes the opposite approach: the model owns a small folder of ordinary markdown files (`PERSONA.md`, `MEMORY.md`, and `notes/*.md`) that you can open, edit, back up, or restore with any text editor.

## How it works

### Conversations and media

You talk to Chandra in a private Telegram chat or a shared group. Only Telegram user IDs listed in `TELEGRAM_USER_IDS` can talk to it; if `TELEGRAM_GROUP_ID` is set, those same users share one group thread alongside their private chats.

Each chat keeps its own transcript in `state.json`. When someone sends several messages or a multi-photo album in quick succession, Chandra waits 1.5 seconds and coalesces them into a single turn so it responds once with the full context.

Chandra handles three kinds of media out of the box:

- Photos and images are saved under `inbox/` and attached to the model on the turn they arrive. On later turns only the saved path stays in the transcript, and the model can re-open an older image or inspect a PDF with `read_file`.
- Files are saved under `inbox/` and can be inspected or sent back with `send_file`.
- Voice notes are transcribed with `openai/whisper-large-v3-turbo` via OpenRouter and passed into the turn as speech-to-text.

### Agent-maintained markdown memory

Rather than forcing household information into rigid database tables, Chandra maintains a small markdown workspace on disk:

- `PERSONA.md` holds standing preferences—tone, formatting, language, and who is in the household. It is loaded on every turn and only edited when someone changes a standing preference.
- `MEMORY.md` is a compact (~1–2 KB) active board of confirmed dates, open items, and pointers to topic files.
- `notes/*.md` holds bulky or topic-specific detail (`notes/groceries.md`, `notes/reading.md`, `notes/supplies.md`, `notes/reminders.md`, and anything else the agent creates).

Every date, plan, or open task written to memory carries a source tag like `[Alex, Dec 11]` so the model can tell confirmed facts apart from guesses and avoid hallucinating plans across nightly maintenance passes.

### Scheduled check-ins, reminders, and consolidation

Chandra runs three kinds of background work without needing an external cron daemon:

1. Scheduled check-ins (heartbeats) fire at 7:30 AM, 12:00 PM, 3:00 PM, 7:30 PM, and 11:00 PM Pacific Time. Each check-in runs read-only with `HEARTBEAT.md`, `PERSONA.md`, `MEMORY.md`, and a bounded window of recent chat history (the last 7 days or 24 messages, capped at 20,000 tokens). Silence is the default: if nothing warrants interrupting, the model replies `[[no response]]` and nothing is sent or recorded. If a human sends a live message while a check-in is running, the check-in is canceled immediately so the reply is never delayed.
2. Timed reminders live in `notes/reminders.md` as bullet lines with `YYYY-MM-DD HH:MM` timestamps. The scheduler scans that file locally every minute (zero tokens) and only invokes the model when a reminder is actually due, removing the line once delivered.
3. Memory consolidation runs in two places: a silent pass 4 minutes after a live chat goes quiet (while that chat's full transcript is still warm in the provider's prompt cache), and a 2:30 AM cross-chat sweep covering the last 36 hours so `MEMORY.md` stays lean and consistent across private and group chats.

### Message envelope format

In a group chat with multiple people, timestamps, replies, photos, and voice notes, plain `"role": "user"` strings lose too much context. Chandra wraps every user message in an XML-like `<message>` envelope carrying structured metadata:

```xml
<message sender="alex" sender_id="1000000001" chat_id="-1001234567890" message_id="412" time="2026-12-12T10:15:00-08:00" weekday="Saturday">
<reply_to message_id="409" sender="sam">Can you grab coffee on the way back?</reply_to>
<caption>Which roast did you want?</caption>
<attachment path="inbox/412-photo.jpg" name="412-photo.jpg" mime="image/jpeg" size="184220"/>
</message>
```

Voice notes use `<voice>transcribed text</voice>` in place of plain body text so the model knows to account for occasional speech-to-text slips on proper names. The message text itself is XML-escaped so stray `<` or `&` characters cannot break tag structure.

`PERSONA.md` and `MEMORY.md` are deliberately *not* XML-escaped. They are injected verbatim under plain markdown headers (`--- PERSONA.md ---` and `--- MEMORY.md ... ---`) so when the model calls `edit_file`, the `old_text` it copies from context matches the raw bytes on disk instead of failing on `&amp;` or `&quot;` mismatches.

When the model wants to ping someone in a group chat, it writes `[[Alex|1000000001]]` using the `sender_id` from their envelope. Chandra translates that into Telegram's `<a href="tg://user?id=1000000001">Alex</a>` mention syntax before sending.

### Prompt caching strategy

LLM providers cache the longest byte-identical leading prefix of a request—tool definitions first, then the system prompt, then messages in order. A single changed byte near the start invalidates the cache for every token after it. On a long-running assistant with tens or hundreds of thousands of transcript tokens, naive prompt assembly turns every message into a full uncached prefill.

Chandra arranges every request so the prefix stays immutable across turns:

```text
1. Tool definitions                         (identical on every turn, even read-only check-ins)
2. System prompt: static rules + PERSONA.md (no wall clock; changes only on preference updates)
3. Prior transcript: messages 0 .. N-1      (append-only; historical photos are not re-attached)
4. Working memory: MEMORY.md + notes list   (spliced AFTER history, right before the latest turn)
5. Latest user <message> (+ arriving photo) (the only uncached suffix)
6. Tool-call rounds within this turn        (cached across rounds 1..K of the same turn)
```

Five specific choices keep cache hit rates high in practice:

- **No clock or memory in the system prompt.** The model reads the current time from the `time` and `weekday` attributes on the latest `<message>`. Because `MEMORY.md` sits right before that final message rather than at the top of the prompt, editing memory never busts the cached transcript ahead of it.
- **Identical tool schemas on read-only heartbeats.** Removing `write_file` and `edit_file` from the request's `tools` array during check-ins would change token zero and miss the entire cache. Instead, Chandra sends the exact same tool definitions on every turn and rejects writes at execution time when `ReadOnlyTools` is set.
- **Photos attach only on their arrival turn.** Keeping a sliding window of the last few photos mutates older user messages as new messages arrive, breaking prefix stability. Chandra attaches base64 image data only for the newly arrived message (or coalesced album batch); earlier turns keep only the `<attachment path="inbox/..."/>` reference, and the model can re-open any older image or PDF with `read_file`.
- **Sticky provider routing on OpenRouter.** OpenRouter routes across multiple upstream inference providers that do not share KV caches. Bouncing turn 1 to provider A and turn 2 to provider B forces a cold prefill on every hop. `OPENROUTER_PROVIDER_ORDER` pins a preferred provider list (with `allow_fallbacks: true` for availability) so consecutive turns land on the same cache.
- **Warm post-chat consolidation and bounded heartbeats.** Interactive transcripts grow up to an estimated 800,000 tokens before summarizing older turns (850,000 hard cap). Four minutes after a conversation goes quiet, Chandra runs its silent consolidation pass directly on top of that chat's warm cache instead of paying to re-read everything cold hours later. Scheduled check-ins run on a bounded slice (last 7 days or 24 messages, capped at 20,000 tokens) so five daily check-ins stay inexpensive regardless of transcript length.

### Defenses and failure modes

Running an always-on agent against a real household surfaces failure modes that rarely show up in single-turn demos. Chandra builds defenses directly into the runtime for each class of bug:

- **Memory drift and hallucinated plans.** Unattended nightly passes over quiet weeks can compound speculative notes into invented trips or synthetic deadlines, and unanswered morning check-ins can feed back into memory until the bot sounds like a broken record. Chandra counters this from four angles: every stored fact or task requires a `[who, date]` provenance tag; scheduled check-ins are read-only and default to silence (`[[no response]]`, which is never written to `state.json`); unanswered heartbeat turns are stripped before building the nightly digest; and the nightly digest is restricted to the last 36 hours, split fairly across chats, and trimmed strictly on whole-line boundaries.
- **Tool-stripping amnesia.** Early versions stripped `write_file` and `edit_file` calls from `state.json` after each turn to save tokens. That caused the model to see its own reply ("I updated your list") with no record of the edit, assume it had hallucinated the save, and fall into paranoid `read_file` loops. Chandra now strips only `list_files` and text-only `read_file` dumps while keeping `write_file` and `edit_file` calls in the transcript.
- **Forged envelopes and fragile Telegram markup.** Models occasionally imitate the `<message>` wrapper and hallucinate the user's next message inside their own reply; `StripAssistantEnvelopes` removes any `<message>` blocks from assistant output before delivery or persistence. On outbound delivery, `FormatHTML` extracts `[[Name|id]]` mentions into NUL-delimited placeholders before HTML escaping and markdown conversion so underscores in names cannot corrupt link tags; if Telegram still rejects HTML parsing, delivery falls back to plain text, and if the quoted message was deleted mid-turn, it retries without `reply_parameters`.
- **Bursts, concurrency, and stale commits.** Rapid-fire texts and multi-photo albums are buffered for 1.5 seconds (guarded by a per-chat monotonic `batchSeq` against timer races) so they run as a single turn rather than producing contradictory back-to-back replies. All per-chat state (`run`, `queue`, `pending`, timers, and a reset generation counter `gen`) lives in a single `chatSlot` struct under one mutex: network I/O never holds the lock, every commit verifies `slot.gen == gen` so an in-flight turn from before `/reset` can never contaminate the cleared thread, and incoming human messages immediately preempt any running heartbeat.
- **Workspace jail, crash safety, and sandboxing.** File reads and writes are jailed inside `CHANDRA_DATA_DIR`, resolving symlinks up to the deepest existing ancestor so nested writes cannot escape via symlinks. Agent writes are restricted to `PERSONA.md`, `MEMORY.md`, and `notes/`—never `state.json`, `HEARTBEAT.md`, `inbox/`, or `backups/`. State and markdown writes go through temp-file + `fsync` + atomic `rename` (`WriteAtomic`), Telegram update offsets persist before launching work for at-most-once dispatch, and `PERSONA.md`/`MEMORY.md` are backed up daily (30 snapshots retained). The `eval` tool uses non-Turing-complete CEL with a runtime cost limit (`100,000`) and duration bounds (`±100,000` days) to prevent CPU hangs or `int64` wraparound. Telegram error strings redact the bot token before logging.
- **Upstream retries without retry storms.** OpenRouter chat completions and Whisper transcriptions retry transient `502`/`503`/`504` errors and `429` rate limits (both HTTP status `429` and OpenRouter's HTTP 200 JSON-body `code: 429`) with exponential backoff. Scheduled heartbeats, reminders, and nightly passes enforce a 10-minute in-memory attempt cooldown so an outage cannot trigger a 1-minute retry storm, while recording persisted completion timestamps only on success so a preempted check-in still gets a clean retry.

### Tools and commands

Built-in local tools live in `internal/agent/tools.go`:

- `list_files`, `read_file`, `write_file`, `edit_file` — jailed to the data directory, with writes restricted to `MEMORY.md`, `PERSONA.md`, and `notes/`.
- `send_file` — sends a photo or document back to Telegram.
- `eval` — evaluates sandboxed [CEL (Common Expression Language)](https://cel.dev) expressions with `now`, `days()`, `days_between()`, and `avg()` helpers so the model computes budgets, dates, and pace durations accurately instead of doing mental arithmetic.

Chandra also enables OpenRouter's built-in web search and URL fetch tools with per-turn budgets. Any tool registered with `Confirm: true` pauses and asks the user to send `/confirm` before executing.

Telegram commands:

| Command | Action |
| --- | --- |
| `/cancel` | Stop the current task or clear a buffered message |
| `/reset` | Clear the current chat's transcript (keeps `PERSONA.md`, `MEMORY.md`, and `notes/`) |
| `/confirm` | Run a tool action that requested confirmation |
| `/heartbeat` | Trigger a check-in turn on demand |
| `/memory` | Run the cross-chat memory consolidation pass now |

## Quick start

### 1. Create a Telegram bot

1. Message [@BotFather](https://t.me/BotFather) on Telegram, run `/newbot`, and copy the bot token.
2. Find your numeric Telegram user ID (for example via [@userinfobot](https://t.me/userinfobot)).
3. If you want Chandra in a shared group chat, disable Group Privacy in BotFather (`/setprivacy` -> `Disable`) so the bot can read normal group messages, add it to the group, and find the group's negative chat ID (for example `-100...`).

### 2. Configure and run locally

Requires Go 1.24+ and an [OpenRouter](https://openrouter.ai) API key.

```bash
export TELEGRAM_BOT_TOKEN="123456:ABC..."
export OPENROUTER_API_KEY="sk-or-v1-..."
export TELEGRAM_USER_IDS="123456789"         # comma-separated for multiple users

# Optional
export TELEGRAM_GROUP_ID="-1001234567890"  # shared group for the users above
export OPENROUTER_MODEL="deepseek/deepseek-v4.1-flash-1017"
export OPENROUTER_PROVIDER_ORDER="cohere,deepinfra,deepseek,fireworks,relace"
export CHANDRA_DATA_DIR="data"

go run .
```

Set `OPENROUTER_PROVIDER_ORDER=auto` if you want OpenRouter's default routing instead of a pinned provider preference.

## Data directory layout

On first run Chandra creates its workspace under `CHANDRA_DATA_DIR` (default `data/`):

```text
data/
  state.json                              # Telegram update offset and per-chat transcripts
  PERSONA.md                              # Standing identity, tone, and people context
  MEMORY.md                               # Compact active board of confirmed facts and pointers
  HEARTBEAT.md                            # Focus guidelines for scheduled check-ins
  notes/                                  # Agent-created topic files (reminders, groceries, etc.)
  inbox/                                  # Photos and files received from Telegram
  backups/persona/PERSONA-YYYY-MM-DD.md   # Daily snapshot (newest 30 kept)
  backups/memory/MEMORY-YYYY-MM-DD.md     # Daily snapshot (newest 30 kept)
```

Both `PERSONA.md` and `MEMORY.md` are backed up once per day and before maintenance passes. To roll back an unwanted edit, copy any backup over `PERSONA.md` or `MEMORY.md`; the next message reads it directly from disk.

## Deploying on Linux (systemd)

Build a static Linux binary:

```bash
CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -ldflags="-s -w" -o chandra .
```

On the target host:

1. Create a dedicated `chandra` user and data directory (`/var/lib/chandra`), owned by `chandra:chandra`.
2. Copy `deploy/chandra.env.example` to `/etc/chandra.env` (`chmod 600`), fill in your secrets, and set `CHANDRA_DATA_DIR=/var/lib/chandra`.
3. Install the binary to `/usr/local/bin/chandra` and `deploy/chandra.service` to `/etc/systemd/system/chandra.service`, then enable and start the unit:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now chandra
sudo journalctl -u chandra -f
```

## Project layout

- `main.go`, `config.go`, `app.go`, `turn.go`, `inbound.go`, `schedule.go`, `digest.go` — Telegram update loop, per-chat serialization and burst coalescing, media ingestion, turn orchestration, and scheduling.
- `internal/agent` — multi-round tool loop, prompt assembly, token compaction, and sandboxed CEL `eval` tool.
- `internal/workspace` — path-jailed filesystem store, atomic writes, daily backups, and image/PDF encoding.
- `internal/telegram` — Bot API client, attachment classification, HTML rendering, and message splitting.
- `openrouter` — OpenRouter chat completion and audio transcription client with retries and provider routing.

## Development

```bash
go test -race -count=1 ./...
go vet ./...
```
