# Configuration de l'entrainement distant.
# Ce fichier est "source" par tous les autres scripts remote/*.sh
#
# Modifie ces valeurs si besoin. REMOTE est l'alias SSH (~/.ssh/config)
# ou bien user@hote. Aucun mot de passe ici : on s'appuie sur les cles SSH.
#
# Choix du serveur (par ordre de priorite) :
#   1. option  -s NOM  ou  --server NOM  passee a n'importe quel script
#   2. variable d'environnement REMOTE  (ex: REMOTE=yoda ./remote/sync.sh)
#   3. valeur par defaut DEFAULT_REMOTE ci-dessous
#
# Serveurs connus : solo, yoda, kenobi, leia (alias SSH dans ~/.ssh/config)

DEFAULT_REMOTE="solo"

# Extrait l'option -s/--server des arguments du script appelant, sans
# perturber les autres arguments (config.sh etant "source", on peut
# reecrire les parametres positionnels via 'set --').
_REMOTE_FROM_ARG=""
_rest_args=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    -s|--server)
      _REMOTE_FROM_ARG="${2:-}"
      shift 2 || { echo "Option $1 : nom de serveur manquant" >&2; exit 2; }
      ;;
    --server=*)
      _REMOTE_FROM_ARG="${1#*=}"
      shift
      ;;
    *)
      _rest_args+=("$1")
      shift
      ;;
  esac
done
set -- ${_rest_args[@]+"${_rest_args[@]}"}

# Alias ou cible SSH (ex: "solo", "yoda", "ubuntu@1.2.3.4")
REMOTE="${_REMOTE_FROM_ARG:-${REMOTE:-$DEFAULT_REMOTE}}"

# Dossier du projet sur le serveur (cree automatiquement)
REMOTE_DIR="${REMOTE_DIR:-~/agri/ol/perception}"

# Nom du venv sur le serveur
REMOTE_VENV="${REMOTE_VENV:-.venv}"

# Index PyTorch : cu128 obligatoire pour les GPU Blackwell (RTX 50xx)
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
