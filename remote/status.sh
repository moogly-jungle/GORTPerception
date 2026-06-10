#!/usr/bin/env bash
# Affiche l'etat de l'entrainement distant : process, GPU, et logs.
#
# Usage :
#   ./remote/status.sh        # etat + 40 dernieres lignes de log
#   ./remote/status.sh -f     # suit le log en continu (Ctrl-C pour quitter)
#   ./remote/status.sh -s yoda   # cible un autre serveur (solo, yoda, kenobi, leia)
set -euo pipefail
cd "$(dirname "$0")"
source ./config.sh

FOLLOW=0
[ "${1:-}" = "-f" ] && FOLLOW=1

if [ "$FOLLOW" = "1" ]; then
  ssh -t "${REMOTE}" "cd \$(eval echo ${REMOTE_DIR}) && tail -f runs/train.log"
  exit 0
fi

ssh "${REMOTE}" "REMOTE_DIR='${REMOTE_DIR}' bash -s" <<'EOSSH'
set -euo pipefail
REMOTE_DIR=$(eval echo "$REMOTE_DIR")
cd "$REMOTE_DIR"

echo "=== Process ==="
if [ -f runs/train.pid ] && kill -0 "$(cat runs/train.pid)" 2>/dev/null; then
  echo "Entrainement EN COURS (PID $(cat runs/train.pid))"
else
  echo "Aucun entrainement actif."
fi

echo; echo "=== GPU ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu \
  --format=csv 2>/dev/null || echo "nvidia-smi indisponible"

echo; echo "=== 40 dernieres lignes de log ==="
[ -f runs/train.log ] && tail -40 runs/train.log || echo "(pas de log)"
EOSSH
