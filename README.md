# Chandra

Personal Telegram assistant in a single Go binary. It keeps a conversation per chat, loads standing persona and memory files on every turn, runs scheduled check-ins, and calls tools.

## What it does

- Chats with you on Telegram, with recent conversation saved in `state.json`. Each user message is sent to the model as `<message>` with `sender`, `sender_id`, `time`, and `weekday`. A caption is `<caption>`, a file is `<attachment path="inbox/..." name="..." mime="..." size="...">`, and a Telegram reply is a `<reply_to>` quote of the earlier message. Chandra's answer quotes the message it is answering. Addressing someone as `[[Name|sender_id]]` pings them.
- Separates household preferences from sourced working state:
  - `PERSONA.md` (`<persona>`) holds household tone, formatting, language preferences, and people context (operational and heartbeat rules live in code). `read_persona` and `edit_persona` read and update it when you change a standing preference.
  - `MEMORY.md` (`<memory>`) holds strictly sourced household facts, confirmed dates, lists, and user-stated tasks—not model-invented plans or lookahead notes. `read_memory` and `edit_memory` read and update it.
- Keeps the chat transcript token-efficient: internal `edit_memory` / `edit_persona` tool rounds are not persisted in `state.json` after the turn finishes, because the updated files are loaded fresh on the next turn.
- Accepts a photo, a file, or a voice note. A voice note is transcribed with `openai/whisper-large-v3-turbo` and the words are sent to the chat model as `<voice>`. A photo or file is saved under `inbox/`. A recent JPEG, PNG, or GIF is shown to the model; after a few more messages only the saved path remains.
- Answers only the user IDs in `TELEGRAM_USER_ID`. Each of them has a private chat. If `TELEGRAM_GROUP_ID` is set, those users share that one group conversation.

`/cancel` stops the current task. `/reset` clears the conversation. `/confirm` runs a tool that asked for confirmation. `/heartbeat` runs a check-in now. `/memory` runs the deep memory update now.

At 7:30 AM, 12:00 PM, 3:00 PM, 7:30 PM, and 11:00 PM PT Chandra gets a max-reasoning check-in turn with `HEARTBEAT.md`, `PERSONA.md`, `MEMORY.md`, and the time. It can message the primary chat (the group if `TELEGRAM_GROUP_ID` is set, otherwise the first ID in `TELEGRAM_USER_ID`). If it replies `[[no response]]`, nothing is sent and the turn is not saved to the chat; a live message arriving during a scheduled check-in cancels it so interactive replies are never delayed. At 2:30 AM PT it runs a silent max-reasoning consolidation pass over recent human conversations to keep `MEMORY.md` accurate and prune passed dates. A message sent during that pass is answered immediately.

The system prompt has no clock. Static instructions and `<persona>` are the cached prefix. `<memory>` is inserted after the prior transcript, immediately before the message being answered, so editing it does not bust that prefix.

Built-in tools are `read_file` and `send_file` (paths relative to the data directory), plus `read_memory`, `edit_memory`, `read_persona`, and `edit_persona`. `read_file` returns text, and attaches a JPEG, PNG, GIF, or PDF for the model to see. The model can also search the web and open a page via OpenRouter server tools, with per-turn search and fetch budgets. Add another capability by registering a `Tool` in `tools.go`.

## Setup

```bash
export TELEGRAM_BOT_TOKEN="..."
export OPENROUTER_API_KEY="..."
export TELEGRAM_USER_ID="..."
# optional
export TELEGRAM_GROUP_ID="-100..."
export OPENROUTER_MODEL="deepseek/deepseek-v4.1-flash-1017"
export CHANDRA_DATA_DIR="data"

go run .
```

## Data layout

```
data/
  state.json                            # Telegram offset and recent chat transcripts
  PERSONA.md                            # standing identity, tone, rules, and people context
  MEMORY.md                             # active calendar, tasks, lists, and working notes
  HEARTBEAT.md                          # checklist for scheduled check-ins
  inbox/                                # files received from Telegram
  backups/persona/PERSONA-YYYY-MM-DD.md # daily copy, newest 30 kept
  backups/memory/MEMORY-YYYY-MM-DD.md   # daily copy, newest 30 kept
```

Both `PERSONA.md` and `MEMORY.md` are backed up once a day (PT). The copy dated a given day holds the file as the day before left it. To restore, copy a backup back over `PERSONA.md` or `MEMORY.md`; the next message picks it up.

## Deploy

A push to `main` runs `.github/workflows/deploy.yml`: tests, then a Linux build, then install over SSH using `CHANDRA_DEPLOY_KEY`. Secrets stay in `/etc/chandra.env` on the server.

A manual install from this checkout:

```bash
GOOS=linux GOARCH=amd64 CGO_ENABLED=0 go build -ldflags="-s -w" -o chandra .
./deploy/deploy-chandra.sh
```

## Tests

```bash
go test -race ./...
```
