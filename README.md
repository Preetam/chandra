# Chandra

Private Telegram assistant in a single Go binary. It keeps per-chat history in `state.json`, stores long-term memory as plain markdown files on disk, and uses OpenRouter for chat, vision, web search, and voice transcription.

## How it works

```mermaid
flowchart LR
    TG["Telegram<br/>(text, photo, file, voice)"] -->|"1.5s burst batch"| Slot["Per-chat chatSlot<br/>(queue + preemption)"]
    Slot --> Engine["Agent Engine<br/>(OpenRouter + tools)"]
    Engine -->|"reply + files"| TG
    Engine <-->|"read / write / edit / delete"| WS["Markdown Workspace<br/>PERSONA.md · MEMORY.md · notes/"]
    Engine -->|"append turn"| State["state.json"]
    Sched["Scheduler<br/>heartbeats · reminders · 2:30 AM tidy"] --> Slot
    Slot -.->|"4 min silence<br/>(warm cache)"| Engine
```

### Chats and media

Only Telegram users listed in `TELEGRAM_USER_IDS` can talk to the bot. Each user gets a private chat; if `TELEGRAM_GROUP_ID` is set, those same users share one group thread.

Rapid messages and multi-photo albums are buffered for 1.5 seconds and sent to the model as one turn.

- **Photos / images**: saved to `inbox/` and attached on the turn they arrive. Older images stay in the transcript as paths and can be re-opened with `read_file`.
- **Files**: saved to `inbox/`; the model can inspect text/PDFs with `read_file` and send files back with `send_file`.
- **Voice notes**: transcribed via `openai/whisper-large-v3-turbo` and passed to the model as `<voice>...</voice>`.

### Memory and workspace

The model manages its own markdown files inside `CHANDRA_DATA_DIR`:

- `PERSONA.md` — tone, formatting, and household context. Loaded on every turn; edited only when a standing preference changes.
- `MEMORY.md` — short (~1–2 KB) active board of confirmed dates, open tasks, and pointers to topic files.
- `notes/*.md` — detail files created by the model (`notes/groceries.md`, `notes/reminders.md`, etc.).

Those files are shared: every chat can read them. Each private chat also has a folder no other chat can open, `private/<chat_id>/`, with its own `MEMORY.md` (loaded right after the shared one), `notes/`, reminders, and `inbox/`. When a group chat is configured, a 1:1 can read the shared files but write only to its own folder and `PERSONA.md`, so what someone tells Chandra privately stays there. Group turns, check-ins, and the 2:30 AM pass run without access to any private folder, and the 2:30 AM pass reads only group messages, so nothing private can be carried into a shared file or a group reply.

Every date, plan, or task written to memory carries a source tag (`[Alex, Dec 11]`) so scheduled passes do not mix guesses with confirmed facts.

### Message envelope

Each user message is wrapped in a `<message>` block so the model sees sender, time, replies, and attachments:

```xml
<message sender="alex" sender_id="1000000001" chat_id="-1001234567890" message_id="412" time="2026-12-12T10:15:00-08:00" weekday="Saturday">
<reply_to message_id="409" sender="sam">Can you grab coffee on the way back?</reply_to>
<caption>Which roast did you want?</caption>
<attachment path="inbox/412-photo.jpg" name="412-photo.jpg" mime="image/jpeg" size="184220"/>
</message>
```

User text is XML-escaped. `PERSONA.md` and `MEMORY.md` are injected raw (not XML-escaped) so `edit_file` matches the exact bytes on disk.

To ping someone in a group chat, the model writes `[[Alex|1000000001]]`, which Chandra converts to a Telegram mention (`<a href="tg://user?id=1000000001">Alex</a>`).

### Scheduled check-ins, reminders, and consolidation

- **Heartbeats**: run at 7:30 AM, 12:00 PM, 3:00 PM, 7:30 PM, and 11:00 PM PT, read-only, over `HEARTBEAT.md` and a bounded recent window (last 7 days or 24 messages, max 20k tokens). If nothing needs attention, the model replies `[[no response]]` and nothing is sent or saved. A live user message cancels an in-flight heartbeat immediately.
- **Timed & recurring reminders**: bullet lines in `notes/reminders.md` with either `YYYY-MM-DD HH:MM` (one-off) or `daily HH:MM` (recurring), plus an optional `chat:<id>` target. Reminders asked for in a 1:1 live in `private/<chat_id>/notes/reminders.md` and fire only in that chat. Checked locally every minute (zero tokens); the model only runs when due.
- **Memory consolidation**: runs silently 4 minutes after a chat goes quiet (while the prompt cache is warm), plus a 2:30 AM PT cross-chat sweep over the last 36 hours. The post-chat pass first traces each fact Chandra stated in the chat that just ended back to a source. A mistake that matters is fixed in the files and left as a "Correct next time" line in `MEMORY.md`, which the next live reply in that chat opens with and then deletes.

### Prompt caching

LLM providers cache the longest identical leading prefix of a request. Chandra orders every request so the stable prefix comes first and everything that changes sits at the tail:

```mermaid
flowchart LR
    subgraph Cached["Cached prefix (byte-identical across turns)"]
        direction LR
        T["1. Tool schemas<br/>(same even on read-only checks)"] --> S["2. System prompt<br/>static rules + PERSONA.md<br/>(no clock)"] --> H["3. Prior transcript<br/>messages 0..N-1<br/>(no old photos)"]
    end
    subgraph Tail["Uncached tail (changes per turn)"]
        direction LR
        M["4. MEMORY.md<br/>+ notes/ list"] --> U["5. Latest message<br/>(+ arriving photo)"] --> R["6. Tool rounds<br/>(cached within turn)"]
    end
    H --> M
```

Why this layout:

- No clock or `MEMORY.md` in the system prompt, so time passing or editing memory never invalidates the cached transcript.
- Read-only heartbeats send the same tool schemas as live chats and reject `write_file`/`edit_file`/`delete_file` at execution time instead of changing token 0.
- Photos attach only on their arrival turn so earlier user messages never change bytes.
- Provider routing is pinned to a cache-friendly order (`cloudflare,together,deepinfra,fireworks,cohere`, fallbacks enabled) so consecutive turns stay on one upstream. Override with `OPENROUTER_PROVIDER_ORDER`, or set it to `auto` to let OpenRouter route freely.
- Interactive transcripts compact by token estimate (800k threshold, 850k hard cap). Post-chat consolidation reuses the warm cache 4 minutes after a chat stops.

In practice, this keeps ~80–85% of prompt tokens cached overall (90–99% on active threads and repeat check-ins).

### Built-in defenses

- **No memory self-feeding**: heartbeats are read-only, silent check-ins are not saved, unanswered heartbeat pings are excluded from the nightly digest, and the digest only reads the last 36 hours on whole-line boundaries with per-chat byte budgets.
- **No edit amnesia**: `list_files` and text-only `read_file` outputs are stripped from `state.json` after a turn, while `write_file` and `edit_file` stay so later turns know an edit happened.
- **Forged envelopes & Telegram markup**: any `<message>` blocks emitted by the model are stripped (`StripAssistantEnvelopes`). Mentions are held in NUL-delimited placeholders during HTML escaping; if Telegram rejects HTML or a deleted reply target, delivery retries as plain text or without the quote.
- **Per-chat concurrency**: one `chatSlot` per chat holds the active run, queue, pending burst batch, timers, `batchSeq`, and reset generation `gen`. Network calls never hold the mutex, and stale turns from before `/reset` cannot commit or reply.
- **Filesystem & sandbox**: all reads/writes are jailed to `CHANDRA_DATA_DIR` with ancestor symlink checks. Agent writes are limited to `PERSONA.md`, `MEMORY.md`, and `notes/` (shared, or the chat's own under `private/<chat_id>/`), and the file tools cannot open `state.json`, `backups/`, or another chat's private folder. Writes use temp-file + `fsync` + atomic rename. Update offsets persist before launching work. `mz_eval` runs each program in a new [mz](https://github.com/Preetam/mz) runtime with a step limit and no access to files or the network. Bot tokens are redacted from logs.
- **Retries without storms**: OpenRouter chat and Whisper retry HTTP 429, JSON-body `code: 429`, and 502/503/504 with exponential backoff. Scheduled jobs enforce a 10-minute attempt cooldown and only record completion timestamps on success.

### Tools and commands

Local tools (`internal/agent/tools.go`): `list_files`, `read_file`, `write_file`, `edit_file`, `delete_file` (scoped to `notes/`, archived to `backups/deleted/`), `send_file`, and `mz_eval` (a calculator that runs [mz](https://github.com/Preetam/mz) programs, with `time.` functions for dates and durations). OpenRouter server tools (`web_search`, `web_fetch`) are also enabled with per-turn budgets. Any tool with `Confirm: true` waits for `/confirm`.

Commands: `/cancel` (stop current turn or clear buffered message), `/reset` (clear transcript), `/confirm` (run pending tool), `/heartbeat` (run check-in now), `/memory` (run consolidation now), `/thinking` (turn the live view of the model's reasoning off or on for the sender).

**Live thinking**: during a chat turn the model's reasoning is shown as it is generated to the person who asked and nobody else: a "Thinking…" label with the reasoning, searches and pages read so far growing in a quote (up to 32,000 characters), as a draft in a private chat or an ephemeral message in a group, removed when the reply is sent. Telegram only lets a bot send ephemeral messages where it is a **group administrator**; without that, a group shows nothing. Making the bot an administrator can turn a basic group into a supergroup with a **new chat ID**, which locks the bot out until the ID is changed in `TELEGRAM_GROUP_ID`, in `state.json` (the thread key and `chat_id` values) and in any `chat:<id>` target in `notes/reminders.md`. Reasoning is unfiltered and draws on notes other members may not have seen, which is why a group never shows it to everyone. It is on until someone sends `/thinking`. The display only observes: a failed stream is retried as an ordinary call, and a Telegram error turns the display off for that turn. Check-ins and maintenance passes are not streamed. Streamed calls use OpenRouter's `/responses` endpoint, because `/chat/completions` withholds reasoning until thinking ends whenever a server tool is declared; both render the same prompt, so they share one prefix cache.

## Setup

Requires Go 1.25+, a Telegram bot token ([@BotFather](https://t.me/BotFather)), and an [OpenRouter](https://openrouter.ai) API key. For group chats, disable Group Privacy in BotFather (`/setprivacy` -> `Disable`).

```bash
export TELEGRAM_BOT_TOKEN="123456:ABC..."
export OPENROUTER_API_KEY="sk-or-v1-..."
export TELEGRAM_USER_IDS="123456789"         # comma-separated for multiple users

# Optional
export TELEGRAM_GROUP_ID="-1001234567890"
export OPENROUTER_MODEL="deepseek/deepseek-v4.1-flash-1214"
export OPENROUTER_PROVIDER_ORDER=""          # optional: comma-separated provider slugs, or "auto"
export CHANDRA_DATA_DIR="data"

go run .
```

## Data layout

```text
data/
  state.json                              # Telegram offset and per-chat transcripts
  PERSONA.md                              # Standing tone, rules, and household context
  MEMORY.md                               # Compact active board and pointers
  HEARTBEAT.md                            # Scheduled check-in guidelines
  notes/                                  # Agent-created topic files and reminders
  inbox/                                  # Files and photos received in the group
  private/<chat_id>/                      # One private chat's own MEMORY.md, notes/, and inbox/
  backups/persona/PERSONA-YYYY-MM-DD.md   # Daily snapshot (newest 30 kept)
  backups/memory/MEMORY-YYYY-MM-DD.md     # Daily snapshot (newest 30 kept)
  backups/private/<chat_id>/              # Daily snapshot of each private MEMORY.md (newest 30 kept)
  backups/deleted/                        # Archived notes removed by delete_file (newest 30 kept)
```

To roll back a bad edit, copy any backup over `PERSONA.md` or `MEMORY.md`.

## Deploy (Linux / systemd)

```bash
CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -ldflags="-s -w" -o chandra .
```

On the server:

1. Create a `chandra` user and `/var/lib/chandra` owned by `chandra:chandra`.
2. Copy `deploy/chandra.env.example` to `/etc/chandra.env` (`chmod 600`) and fill in secrets.
3. Install `chandra` to `/usr/local/bin/chandra` and `deploy/chandra.service` to `/etc/systemd/system/chandra.service`.
4. `sudo systemctl daemon-reload && sudo systemctl enable --now chandra`

## Development

```bash
go test -race -count=1 ./...
go vet ./...
```
