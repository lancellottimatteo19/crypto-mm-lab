#!/usr/bin/env bash
# Install the collector (v2) on Ubuntu. Run as root from the folder that holds collector.py:
#   bash install.sh
#
# Layout on the server:
#   /home/raven/collector   code, Python environment (.venv), logs/
#   /home/raven/data        market data (Parquet)
#
# The service is STARTED if it is not running. If it is already running it is NOT
# restarted (a restart leaves a gap of a few seconds): after an update, restart it
# yourself with `systemctl restart raven-collector-v2`, or run the new version next to
# the old one and switch over (see DECISIONS.md, "Updating without a gap").
set -euo pipefail
SRC="$(cd "$(dirname "$0")" && pwd)"
DEST=/home/raven/collector
DATA=/home/raven/data
FILES="collector.py compact.py config.yaml check_data.py requirements.txt venues.py venues.yaml"

apt-get install -y python3-venv
id raven >/dev/null 2>&1 || useradd --create-home --shell /bin/bash raven
mkdir -p "$DEST" "$DATA"

# backup of the code currently installed here (data and logs are not touched)
if [ -f "$DEST/collector.py" ]; then
    BACKUP="$DEST/backup-$(date -u +%Y%m%d-%H%M%S)"
    mkdir -p "$BACKUP"
    for f in $FILES; do [ -f "$DEST/$f" ] && cp "$DEST/$f" "$BACKUP/"; done
    echo "Previous code saved in $BACKUP"
fi

for f in $FILES; do cp "$SRC/$f" "$DEST/"; done
chown -R raven:raven "$DEST" "$DATA"
[ -d "$DEST/.venv" ] || sudo -u raven python3 -m venv "$DEST/.venv"
sudo -u raven "$DEST/.venv/bin/pip" install --quiet -r "$DEST/requirements.txt"

cp "$SRC"/raven-collector-v2.service "$SRC"/raven-venues.service "$SRC"/raven-compact.service "$SRC"/raven-compact.timer /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now raven-collector-v2      # starts it only if it is not running
systemctl enable --now raven-venues            # other venues, separate process
systemctl enable --now raven-compact.timer
sleep 5
systemctl --no-pager status raven-collector-v2 | head -12
systemctl --no-pager list-timers raven-compact.timer
echo "Done. Live logs: journalctl -u raven-collector-v2 -f"
