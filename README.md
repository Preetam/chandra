# Chandra

Personal Telegram assistant. One Go binary. It keeps a conversation per chat and can call tools.

## What it does

- Chats with you on Telegram, with follow-up context saved in `state.json`. Each user message is sent to the model as `<message>`. A caption is `<caption>`, a file is `<attachment path="inbox/..." name="..." mime="..." size="...">`, and a Telegram reply is a `<reply_to>` quote of the earlier message. Chandra's answer quotes the message it is answering. Addressing someone as `[[Name|sender_id]]` pings them.
- Loads `ALWAYS.md` on every turn. `read_always` reads it. `edit_always` replaces exact passages
- Calls registered Go tools, then answers from their results
- Accepts a photo or file, saves it under `inbox/`, and can send text, images, and files back. A recent JPEG, PNG, or GIF is shown to the model; after a few more messages only the saved path remains
- Answers only the user ids in `TELEGRAM_USER_ID`. Each of them has a private chat. If `TELEGRAM_GROUP_ID` is set, those users share that one group conversation.

`/cancel` stops the current task. `/reset` clears the conversation. `/confirm` runs a tool that asked for confirmation.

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
  state.json    # Telegram offset and chat transcripts
  inbox/        # files received from Telegram
```

## Deploy

A push to `main` runs `.github/workflows/deploy.yml`: tests, then a Linux build, then install on `sites.sfo3.infinitynorm.com`. The Actions secret `CHANDRA_DEPLOY_KEY` is an SSH key that can only run `/usr/local/sbin/chandra-deploy`. Secrets stay in `/etc/chandra.env` on the server.

A manual install from this checkout:

```bash
GOOS=linux GOARCH=amd64 CGO_ENABLED=0 go build -ldflags="-s -w" -o chandra .
./deploy/deploy-chandra.sh
```

## Tests

```bash
go test ./...
```
