#!/usr/bin/env bash
# Build linux/amd64 binary and install on sites VM. Run from repo root.
set -euo pipefail

HOST="${CHANDRA_DEPLOY_HOST:-ubuntu@sites.sfo3.infinitynorm.com}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

echo "Building chandra for linux/amd64..."
(
  cd "$ROOT"
  GOOS=linux GOARCH=amd64 CGO_ENABLED=0 go build -o /tmp/chandra-linux-amd64 .
)

echo "Installing binary and unit to $HOST..."
scp /tmp/chandra-linux-amd64 "$HOST:/tmp/chandra"
scp "$ROOT/deploy/chandra.service" "$HOST:/tmp/chandra.service"

ssh "$HOST" 'set -e
  sudo install -m 755 /tmp/chandra /usr/local/bin/chandra
  sudo install -m 644 /tmp/chandra.service /etc/systemd/system/chandra.service
  sudo systemctl daemon-reload
  sudo systemctl enable chandra
  sudo systemctl restart chandra
  systemctl is-active chandra
'

echo "Done. Logs: ssh $HOST journalctl -u chandra -f"
