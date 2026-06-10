#!/usr/bin/env bash
# Lance l'entrainement sur le serveur, en arriere-plan (nohup).
# - (re)genere le dataset YOLO depuis DataSetTag/maize/ sur le serveur
# - demarre train.py sur le GPU, log dans runs/train.log
# - l'entrainement survit a la fermeture de la session SSH
#
# Usage :
#   ./remote/train_remote.sh                  # 100 epochs par defaut
#   ./remote/train_remote.sh --epochs 200 --model yolo26s-pose.pt
#   ./remote/train_remote.sh -s yoda --epochs 100   # cible un autre serveur
#
# Tous les arguments (hors -s/--server) sont transmis tels quels a src/train.py.
set -euo pipefail
cd "$(dirname "$0")"
source ./config.sh

EXTRA_ARGS="$*"

ssh "${REMOTE}" "REMOTE_DIR='${REMOTE_DIR}' REMOTE_VENV='${REMOTE_VENV}' EXTRA_ARGS='${EXTRA_ARGS}' bash -s" <<'EOSSH'
set -euo pipefail
REMOTE_DIR=$(eval echo "$REMOTE_DIR")
cd "$REMOTE_DIR"
PY="$REMOTE_VENV/bin/python"

echo ">> Conversion du dataset (CVAT -> YOLO)"
"$PY" src/prepare_dataset.py --zips DataSetTag/maize --out dataset --val-ratio 0.2

# Stoppe un eventuel entrainement deja en cours
if [ -f runs/train.pid ] && kill -0 "$(cat runs/train.pid)" 2>/dev/null; then
  echo "!! Un entrainement tourne deja (PID $(cat runs/train.pid)). Abandon."
  echo "   Utilise ./remote/status.sh ou stoppe-le avant de relancer."
  exit 1
fi

mkdir -p runs
echo ">> Lancement de l'entrainement (device=0, GPU)"
nohup "$PY" src/train.py --data dataset/data.yaml --device 0 $EXTRA_ARGS \
  > runs/train.log 2>&1 &
echo $! > runs/train.pid
sleep 2
echo ">> Entrainement demarre. PID=$(cat runs/train.pid)"
echo ">> Log : $REMOTE_DIR/runs/train.log"
EOSSH

echo
echo ">> Suis l'avancement avec :  ./remote/status.sh -f"
