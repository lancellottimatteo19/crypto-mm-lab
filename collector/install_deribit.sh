#!/usr/bin/env bash
# Install the Deribit options recorder on Ubuntu. Run as root from the folder that holds
# deribit_options.py:   bash install_deribit.sh
#
# It has its OWN folder and Python environment (/home/raven/deribit), with its own copy
# of collector.py, so it never changes the code of the running collectors.
# Data goes to /home/raven/data/venue=deribit (compacted by the existing hourly timer).
# Undo:  systemctl disable --now raven-deribit
set -euo pipefail
SRC="$(cd "$(dirname "$0")" && pwd)"
DEST=/home/raven/deribit
DATA=/home/raven/data
FILES="collector.py deribit_options.py deribit.yaml requirements.txt"

FREE_GB=$(df --output=avail -BG "$DATA" | tail -1 | tr -dc '0-9')
echo "Free disk space: ${FREE_GB} GB"
if [ "$FREE_GB" -lt 10 ]; then
    echo "Less than 10 GB free: not installing."; exit 1
fi

mkdir -p "$DEST"
if [ -f "$DEST/deribit_options.py" ]; then
    BACKUP="$DEST/backup-$(date -u +%Y%m%d-%H%M%S)"
    mkdir -p "$BACKUP"
    for f in $FILES; do [ -f "$DEST/$f" ] && cp "$DEST/$f" "$BACKUP/"; done
    echo "Previous code saved in $BACKUP"
fi
for f in $FILES; do cp "$SRC/$f" "$DEST/"; done
chown -R raven:raven "$DEST"
[ -d "$DEST/.venv" ] || sudo -u raven python3 -m venv "$DEST/.venv"
sudo -u raven "$DEST/.venv/bin/pip" install --quiet -r "$DEST/requirements.txt"

cp "$SRC/raven-deribit.service" /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now raven-deribit
sleep 5
systemctl --no-pager status raven-deribit | head -12
echo "Done. Live logs: journalctl -u raven-deribit -f"
