#!/usr/bin/env bash
# Synchronise le code vers le serveur via rsync.
# N'envoie PAS le venv local, dataset/ genere, runs/, ni les .git.
# DataSetTag/ (les zips) est transfere a la main : utilise --with-data pour
# l'inclure explicitement.
#
# Usage :
#   ./remote/sync.sh              # envoie seulement le code (defaut)
#   ./remote/sync.sh --with-data  # envoie aussi DataSetTag/ (zips)
#   ./remote/sync.sh -s yoda      # cible un autre serveur (solo, yoda, kenobi, leia)
set -euo pipefail
cd "$(dirname "$0")"
source ./config.sh
cd ..   # racine du projet

SEND_DATA=0
[ "${1:-}" = "--with-data" ] && SEND_DATA=1

# Resout ~ cote distant pour rsync
REMOTE_DIR_EXPANDED=$(ssh "${REMOTE}" "eval echo ${REMOTE_DIR}")
ssh "${REMOTE}" "mkdir -p '${REMOTE_DIR_EXPANDED}'"

echo ">> Sync du code vers ${REMOTE}:${REMOTE_DIR_EXPANDED}"
rsync -avz --delete \
  --exclude '.venv/' \
  --exclude 'dataset/' \
  --exclude 'runs/' \
  --exclude '.git/' \
  --exclude '__pycache__/' \
  --exclude 'notebooks/' \
  --exclude '*.pt' \
  src remote requirements.txt \
  "${REMOTE}:${REMOTE_DIR_EXPANDED}/"

if [ "$SEND_DATA" = "1" ]; then
  echo ">> Sync des donnees (DataSetTag/)"
  rsync -avz --delete \
    DataSetTag \
    "${REMOTE}:${REMOTE_DIR_EXPANDED}/"
fi

echo ">> Sync termine."
