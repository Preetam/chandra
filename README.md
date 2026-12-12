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

### Prompt caching and cost control

Long-lived assistants get expensive fast if every turn busts the LLM provider's prompt prefix cache. Chandra structures every request so the leading prefix stays byte-identical across turns:

- The system prompt contains static instructions and raw `PERSONA.md`, with no current clock.
- `MEMORY.md` and a one-line list of `notes/` files are injected after the prior transcript, right before the message being answered. Editing memory never invalidates the cached prefix.
- Read-only check-ins send the exact same tool definitions as interactive turns and enforce read-only restrictions at tool-execution time, avoiding a cache miss at token zero.
- Photos attach only on their arrival turn so earlier messages never change shape in the prefix.
- `OPENROUTER_PROVIDER_ORDER` pins a preferred upstream provider order (with fallbacks enabled) so OpenRouter does not bounce consecutive turns between providers and lose cached prefixes.
- Interactive transcripts grow up to an estimated 800,000 tokens before summarizing older turns (850,000 hard cap), and low-value tool noise (`list_files` and text-only `read_file` calls) is stripped from `state.json` after each turn while preserving `write_file` and `edit_file` calls so the model remembers its own edits.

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
