#!/usr/bin/env bash
# Interrompt proprement l'entrainement en cours sur le serveur distant.
# Lit le PID dans runs/train.pid et envoie SIGTERM (puis SIGKILL si besoin).
#
# Usage :
#   ./remote/stop_remote.sh           # serveur par defaut
#   ./remote/stop_remote.sh -s leia   # cible un autre serveur (solo, yoda, kenobi, leia)
set -euo pipefail
cd "$(dirname "$0")"
source ./config.sh

ssh "${REMOTE}" "REMOTE_DIR='${REMOTE_DIR}' bash -s" <<'EOSSH'
set -euo pipefail
REMOTE_DIR=$(eval echo "$REMOTE_DIR")
cd "$REMOTE_DIR"

if [ ! -f runs/train.pid ]; then
  echo ">> Aucun fichier runs/train.pid : rien a arreter."
  exit 0
fi

PID=$(cat runs/train.pid)
if ! kill -0 "$PID" 2>/dev/null; then
  echo ">> Le process $PID n'est plus actif (deja termine)."
  rm -f runs/train.pid
  exit 0
fi

echo ">> Arret de l'entrainement (PID $PID) avec SIGTERM..."
kill -TERM "$PID" 2>/dev/null || true

# Laisse jusqu'a 10s pour un arret propre
for i in $(seq 1 10); do
  if ! kill -0 "$PID" 2>/dev/null; then
    echo ">> Entrainement arrete proprement."
    rm -f runs/train.pid
    exit 0
  fi
  sleep 1
done

echo ">> Toujours actif apres 10s -> SIGKILL."
kill -KILL "$PID" 2>/dev/null || true
sleep 1
if kill -0 "$PID" 2>/dev/null; then
  echo "!! Impossible d'arreter le process $PID."
  exit 1
fi
echo ">> Entrainement force a s'arreter."
rm -f runs/train.pid
EOSSH
