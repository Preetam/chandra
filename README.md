# Chandra

Personal Telegram assistant. One Go binary. It keeps a conversation per chat and can call tools.

## What it does

- Chats with you on Telegram, with follow-up context saved in `state.json`. Each user message is sent to the model as `<message>`. A caption is `<caption>`, a file is `<attachment path="inbox/..." name="..." mime="..." size="...">`, and a Telegram reply is a `<reply_to>` quote of the earlier message. Chandra's answer quotes the message it is answering. Addressing someone as `[[Name|sender_id]]` pings them.
- Loads `ALWAYS.md` on every turn. `read_always` reads it. `edit_always` replaces exact passages
- Calls registered Go tools, then answers from their results
- Accepts a photo or file, saves it under `inbox/`, and can send text, images, and files back. A recent JPEG, PNG, or GIF is shown to the model; after a few more messages only the saved path remains
- Answers only the user ids in `TELEGRAM_USER_ID`. Each of them has a private chat. If `TELEGRAM_GROUP_ID` is set, those users share that one group conversation.

`/cancel` stops the current task. `/reset` clears the conversation. `/confirm` runs a tool that asked for confirmation. `/heartbeat` runs a check-in now.

At 7:30 AM, 12:00 PM, 3:00 PM, and 7:30 PM PT Chandra gets a check-in turn with `HEARTBEAT.md`, `ALWAYS.md`, and the time. It can message the primary chat (the group if `TELEGRAM_GROUP_ID` is set, otherwise the first id in `TELEGRAM_USER_ID`). If it replies `[[no response]]`, nothing is sent and the turn is not saved to the chat. At 11:30 PM PT it runs a silent nightly consolidation pass to reconcile `ALWAYS.md` with the day's conversation and prune stale items.

The system prompt has no clock, so the provider can cache it until `ALWAYS.md` changes. The `<message>` being answered includes its date and time in `time`, plus the explicit day of week in `weekday`.

Built-in tools are `read_file` and `send_file` (paths relative to the data directory), plus `read_always` and `edit_always`. `read_file` returns text, and attaches a JPEG, PNG, GIF, or PDF for the model to see. The model can also search the web and open a page; OpenRouter does that, and each turn is limited to a few searches. Add another capability by registering a tool; nothing else in the bot has to change.

Older `memories/` files may still be in the data directory. The process does not read or delete them.

## Setup

```bash
export TELEGRAM_BOT_TOKEN="..."
export OPENROUTER_API_KEY="..."
export TELEGRAM_USER_ID="..."
# optional
export OPENROUTER_MODEL="..."
export CHANDRA_DATA_DIR="data"

go run .
```

## Data layout

```
data/
  state.json     # Telegram offset and chat transcripts
  ALWAYS.md      # standing instructions, loaded on every turn and shared by all chats
  HEARTBEAT.md   # checklist for the scheduled check-ins
  inbox/         # files received from Telegram
  backups/always/ALWAYS-YYYY-MM-DD.md   # one copy per day, newest 30 kept
```

`ALWAYS.md` is the only long-term memory and the model rewrites it, so a copy is saved once a day (PT). The copy dated a given day is the file as the day before left it. To restore, copy one back over `ALWAYS.md`; the next message picks it up.

## Deploy

A push to `main` runs `.github/workflows/deploy.yml`: tests, then a Linux build, then install on `example.com`. The Actions secret `CHANDRA_DEPLOY_KEY` is an SSH key that can only run `/usr/local/sbin/chandra-deploy`. Secrets stay in `/etc/chandra.env` on the server.

A manual install from this checkout:

```bash
GOOS=linux GOARCH=amd64 CGO_ENABLED=0 go build -ldflags="-s -w" -o chandra .
./deploy/deploy-chandra.sh
```

## Tests

```bash
go test ./...
```
