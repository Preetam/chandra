# VM Notes — WordPress + Caddy + Chandra

Minimal orientation for this server.
If you drop into the VM with no other context, this should be enough to understand how things are wired.

---

# Overview

Single VM hosting:

- **Caddy** (web server)
- **PHP-FPM 8.3**
- **MariaDB**
- **WordPress** (for `stllr.co`)
- static HTML site (for `isomero*` domains)
- **Chandra** — Go Telegram bot (OpenRouter), systemd service `chandra`, runs as unprivileged user `chandra`

All web/DB data lives on a mounted volume:

```
/mnt/volume_sfo3_01
```

Chandra state defaults to **`/var/lib/chandra`** (see below); you can move it onto the volume with **`CHANDRA_DATA_DIR`** if you want backups in one place.

---

# Key directories

```
/mnt/volume_sfo3_01
├── backups
├── mysql
└── www
```

### Web roots

```
/mnt/volume_sfo3_01/www/stllr
```

WordPress install for:

```
stllr.co
www.stllr.co
```

```
/mnt/volume_sfo3_01/www/isomerous
```

Static site for:

```
isomero.us
www.isomero.us
isomerous.com
www.isomerous.com
```

### Chandra (Telegram bot)

| Item | Path / notes |
|------|----------------|
| Binary | `/usr/local/bin/chandra` |
| systemd unit | `/etc/systemd/system/chandra.service` |
| Secrets | `/etc/chandra.env` (mode `600`, root-owned; systemd reads it, process does not need to read the file) |
| Data root (default) | `/var/lib/chandra` — `state.json`, `inbox/`, `ALWAYS.md` (loaded every turn), `HEARTBEAT.md`, and `backups/always/` (a daily copy of `ALWAYS.md`, newest 30 kept). These are on the same volume as the data, so they cover a bad edit, not losing the VM. Older `memories/` files are left in place. |
| Service user | `chandra` — **not** root; data dir must be `chown chandra:chandra` |

Optional: keep bot data on the volume (same backup story as www/mysql):

```bash
sudo mkdir -p /mnt/volume_sfo3_01/chandra
sudo chown chandra:chandra /mnt/volume_sfo3_01/chandra
# In /etc/chandra.env set:
# CHANDRA_DATA_DIR=/mnt/volume_sfo3_01/chandra
sudo systemctl restart chandra
```

**Networking:** only **outbound HTTPS** (Telegram + OpenRouter). No inbound listener required (long polling).

**Deploy / upgrade:** merging to `main` in `Preetam/chandra` installs the binary. The server-side receiver is `/usr/local/sbin/chandra-deploy` (see `deploy/chandra-deploy.sh`). From a checkout, `./deploy/deploy-chandra.sh` does the same install over your own SSH key.

Secrets stay in `/etc/chandra.env`. Copy `chandra.env.example` there once; deploys do not touch it. Set `TELEGRAM_USER_ID` to one or more numeric Telegram user ids, comma-separated. The process answers those users in private chats. Set `TELEGRAM_GROUP_ID` to a negative group id when they should share one group thread. It will not start until `TELEGRAM_USER_ID` is set.

---

# Caddy config

Location:

```
/etc/caddy/Caddyfile
```

Defines both sites and their document roots.

WordPress uses PHP via:

```
php_fastcgi unix//run/php/php8.3-fpm.sock
```

Meaning:

```
Caddy → PHP-FPM → WordPress
```

---

# Database

MariaDB data directory:

```
/mnt/volume_sfo3_01/mysql
```

WordPress DB:

```
stllr_wp
```

Credentials are in:

```
/mnt/volume_sfo3_01/www/stllr/wp-config.php
```

---

# File permissions model

Files owned by:

```
ubuntu:www-data
```

Where:

- `ubuntu` = admin user
- `www-data` = PHP runtime user

Typical permissions:

```
dirs: 755
files: 644
wp-config.php: 440
```

WordPress needs write access to:

```
wp-content/
```

Chandra: files under `CHANDRA_DATA_DIR` are created by user **`chandra`** (mode `0600` for `state.json` from the app where applicable).

---

# WordPress updates

Configured in:

```
wp-config.php
```

Key settings:

```
WP_AUTO_UPDATE_CORE
FS_METHOD = direct
```

Plugin/theme auto-updates are enabled from the WordPress admin UI.

---

# Important paths

WordPress root:

```
/mnt/volume_sfo3_01/www/stllr
```

Uploads:

```
wp-content/uploads
```

Caddy config:

```
/etc/caddy/Caddyfile
```

PHP socket:

```
/run/php/php8.3-fpm.sock
```

---

# Service commands

Restart services:

```
sudo systemctl restart caddy
sudo systemctl restart php8.3-fpm
sudo systemctl restart mariadb
sudo systemctl restart chandra
```

Check service status:

```
systemctl status caddy
systemctl status php8.3-fpm
systemctl status mariadb
systemctl status chandra
```

---

# Logs

Caddy logs go to systemd journal.

View recent logs:

```
journalctl -u caddy
```

Follow logs live:

```
journalctl -u caddy -f
```

PHP logs:

```
journalctl -u php8.3-fpm
```

Database logs:

```
journalctl -u mariadb
```

Chandra:

```
journalctl -u chandra
journalctl -u chandra -f
```

---

# Useful commands

Check disk usage:

```
du -sh /mnt/volume_sfo3_01/*
du -sh /mnt/volume_sfo3_01/www/*
```

Find largest files:

```
du -ah /mnt/volume_sfo3_01 | sort -rh | head
```

Check PHP processes:

```
ps aux | grep php-fpm
```

Check open ports:

```
ss -tulpn
```

Reload Caddy config:

```
sudo systemctl reload caddy
```

Test Caddy config:

```
sudo caddy validate --config /etc/caddy/Caddyfile
```

---

# If something breaks

Check in this order:

1. `systemctl status caddy`
2. `systemctl status php8.3-fpm`
3. `systemctl status mariadb`
4. `journalctl -u caddy -f`
5. confirm site root exists

```
ls /mnt/volume_sfo3_01/www
```

**Chandra not responding:**

1. `systemctl status chandra`
2. `journalctl -u chandra -n 80 --no-pager`
3. Confirm env and data dir: `sudo ls -la /etc/chandra.env /var/lib/chandra` (or your `CHANDRA_DATA_DIR`)
4. Confirm tokens in `/etc/chandra.env` (no shell history leaks; edit with `sudo nano` / `sudo -e`)

---
