#!/usr/bin/env bash
# Evalue le modele entraine directement sur le serveur (GPU).
# - retrouve le dernier run dans ~/Vision/runs/pose/maize_stem*
# - lance model.val() sur le GPU (device=0) avec dataset/data.yaml
# - affiche mAP50 (box) et mAP50 (pose)
#
# Usage :
#   ./remote/eval_remote.sh                 # serveur par defaut
#   ./remote/eval_remote.sh -s leia         # cible un serveur precis
set -euo pipefail
cd "$(dirname "$0")"
source ./config.sh

ssh "${REMOTE}" "REMOTE_DIR='${REMOTE_DIR}' REMOTE_VENV='${REMOTE_VENV}' bash -s" <<'EOSSH'
set -euo pipefail
REMOTE_DIR=$(eval echo "$REMOTE_DIR")
cd "$REMOTE_DIR"
PY="$REMOTE_VENV/bin/python"

# Dernier run Ultralytics (les runs sont dans ~/Vision/runs/pose/ sur le serveur)
RUN_DIR=$(ls -1dt ~/Vision/runs/pose/maize_stem* 2>/dev/null | head -1)
if [ -z "$RUN_DIR" ]; then
  echo "!! Aucun run trouve dans ~/Vision/runs/pose/maize_stem*" >&2
  exit 1
fi
BEST="$RUN_DIR/weights/best.pt"
echo ">> Run evalue : $RUN_DIR"
echo ">> Poids      : $BEST"
echo

"$PY" - "$BEST" <<'EOPY'
import sys
from ultralytics import YOLO

best = sys.argv[1]
model = YOLO(best)
metrics = model.val(data="dataset/data.yaml", device=0, workers=4)
print("RESULT mAP50_box", round(float(metrics.box.map50), 4))
print("RESULT mAP50_pose", round(float(metrics.pose.map50), 4))
print("RESULT mAP5095_box", round(float(metrics.box.map), 4))
print("RESULT mAP5095_pose", round(float(metrics.pose.map), 4))
EOPY
EOSSH
