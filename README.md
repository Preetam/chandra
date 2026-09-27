# Chandra

Personal Telegram assistant powered by [OpenRouter](https://openrouter.ai).

## What it does

- Chats with you on Telegram (long polling)
- Keeps standing instructions in `ALWAYS.md`
- Appends daily notes under `memories/daily/`
- Heartbeat (daytime, ~hourly) rolls previous week’s dailies into `memories/weekly/` (concat only, no LLM)

## Setup

```bash
export TELEGRAM_BOT_TOKEN="..."
export OPENROUTER_API_KEY="..."
# optional
export OPENROUTER_MODEL="nvidia/nemotron-3-super-120b-a12b:free"
export CHANDRA_DATA_DIR="data"

go run .
```

## Data layout

```
data/
  state.json              # Telegram offset + chat threads
  ALWAYS.md               # standing instructions (every turn)
  memories/
    daily/YYYY-MM-DD.md
    weekly/YYYY-Www.md    # heartbeat rollup
```

## Tools

| Tool | Purpose |
|------|---------|
| `read_always` / `append_always` / `write_always` | Standing instructions |
| `update_daily_memory` / `write_daily_memory` | Daily notes |
| `read_memories` / `search_memories` | Look things up |

## Deploy

Merging to `main` runs `.github/workflows/deploy.yml`: tests, then a Linux build, then install on `sites.sfo3.infinitynorm.com`. The Actions secret `CHANDRA_DEPLOY_KEY` is an SSH key that can only run `/usr/local/sbin/chandra-deploy`. Secrets stay in `/etc/chandra.env` on the server.

A manual install from this checkout:

```bash
GOOS=linux GOARCH=amd64 CGO_ENABLED=0 go build -ldflags="-s -w" -o chandra .
./deploy/deploy-chandra.sh
```

## Tests

```bash
go test ./...
```
