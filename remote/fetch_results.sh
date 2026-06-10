#!/usr/bin/env bash
# Recupere les resultats d'entrainement du serveur vers le Mac.
# Rapatrie le dossier runs/ (poids best.pt, courbes, metriques, log).
#
# Usage : ./remote/fetch_results.sh           # depuis le serveur par defaut
#         ./remote/fetch_results.sh -s yoda   # depuis un autre serveur
set -euo pipefail
cd "$(dirname "$0")"
source ./config.sh
cd ..   # racine du projet

REMOTE_DIR_EXPANDED=$(ssh "${REMOTE}" "eval echo ${REMOTE_DIR}")

echo ">> Recuperation de runs/ depuis ${REMOTE}"
mkdir -p runs
rsync -avz \
  "${REMOTE}:${REMOTE_DIR_EXPANDED}/runs/" \
  runs/

echo ">> Resultats disponibles dans ./runs/"
echo "   Meilleur modele : runs/pose/maize_stem/weights/best.pt"
