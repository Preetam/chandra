#!/bin/bash
# Installed on the server as /usr/local/sbin/chandra-deploy.
# The GitHub Actions key is forced to run: sudo -n /usr/local/sbin/chandra-deploy
# stdin is a tar archive containing ./chandra and ./chandra.service.
set -euo pipefail
umask 077

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

tar -xzf - -C "$tmp" chandra chandra.service

if [ ! -f "$tmp/chandra" ] || [ ! -f "$tmp/chandra.service" ]; then
  echo "archive must contain chandra and chandra.service" >&2
  exit 1
fi

sig=$(od -An -tx1 -N4 "$tmp/chandra" | tr -d ' \n')
if [ "$sig" != "7f454c46" ]; then
  echo "refusing non-ELF chandra binary" >&2
  exit 1
fi

install -m 755 "$tmp/chandra" /usr/local/bin/chandra
install -m 644 "$tmp/chandra.service" /etc/systemd/system/chandra.service
systemctl daemon-reload
systemctl enable chandra
systemctl restart chandra
systemctl is-active --quiet chandra
echo "chandra active"
