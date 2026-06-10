#!/usr/bin/env bash
# Provisionne l'environnement d'entrainement sur le serveur distant.
# - cree le venv (avec ensurepip si pip systeme absent)
# - installe PyTorch + torchvision depuis l'index cu128 (obligatoire RTX 50xx)
# - installe ultralytics
# - verifie que CUDA est bien vu par torch
#
# Usage :
#   ./remote/setup_remote.sh                 # serveur par defaut (solo)
#   ./remote/setup_remote.sh -s yoda         # cible le serveur yoda
#   ./remote/setup_remote.sh --server kenobi
# Serveurs connus : solo, yoda, kenobi, leia
set -euo pipefail
cd "$(dirname "$0")"
source ./config.sh

echo ">> Provisioning sur ${REMOTE} dans ${REMOTE_DIR}"

ssh "${REMOTE}" "REMOTE_DIR='${REMOTE_DIR}' REMOTE_VENV='${REMOTE_VENV}' TORCH_INDEX_URL='${TORCH_INDEX_URL}' bash -s" <<'EOSSH'
set -euo pipefail

# Resout le ~ dans REMOTE_DIR
REMOTE_DIR=$(eval echo "$REMOTE_DIR")

# Cree l'arborescence de travail, y compris les parents agri et agri/ol
echo ">> Creation des repertoires de travail"
mkdir -p ~/agri
mkdir -p ~/agri/ol
mkdir -p "$REMOTE_DIR"
cd "$REMOTE_DIR"

echo ">> Creation du venv ($REMOTE_VENV)"
if [ ! -d "$REMOTE_VENV" ]; then
  python3 -m venv "$REMOTE_VENV" || python3 -m venv --without-pip "$REMOTE_VENV"
fi
PY="$REMOTE_VENV/bin/python"

# Assure pip dans le venv (pip systeme absent sur cette machine)
if ! "$PY" -m pip --version >/dev/null 2>&1; then
  echo ">> pip absent du venv -> ensurepip"
  "$PY" -m ensurepip --upgrade
fi
"$PY" -m pip install --upgrade pip wheel setuptools

echo ">> Installation de PyTorch (index $TORCH_INDEX_URL)"
"$PY" -m pip install --index-url "$TORCH_INDEX_URL" torch torchvision

echo ">> Installation d'ultralytics"
"$PY" -m pip install ultralytics

echo ">> Verification CUDA"
"$PY" - <<'PYEOF'
import torch
print("torch        :", torch.__version__)
print("CUDA dispo   :", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU          :", torch.cuda.get_device_name(0))
    cap = torch.cuda.get_device_capability(0)
    print("Capability   : sm_%d%d" % cap)
PYEOF
echo ">> Setup termine."
EOSSH
