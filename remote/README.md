# Entrainement sur serveur distant

Scripts pour entrainer le modele de detection des tiges sur le serveur GPU
(Ubuntu 24.04, RTX 5070), piloté depuis le Mac.

## Prerequis
- Acces SSH par cle fonctionnel (ici l'alias `solo`).
- Adapter au besoin `remote/config.sh` (`REMOTE`, `REMOTE_DIR`).

## Etapes

```bash
# 1. Envoyer le code sur le serveur (DataSetTag/ se transfere a la main)
./remote/sync.sh

#    Les zips DataSetTag/ sont transferes manuellement. Exemple :
#      rsync -avz DataSetTag/ solo:~/agri/ol/perception/DataSetTag/
#    (ou inclure dans le sync ponctuellement avec : ./remote/sync.sh --with-data)

# 2. Provisionner l'environnement (venv + PyTorch cu128 + ultralytics)
#    A faire une seule fois (ou apres changement de dependances).
./remote/setup_remote.sh

# 3. Lancer l'entrainement en arriere-plan (survit a la deconnexion SSH)
./remote/train_remote.sh --epochs 100 --model yolo26n-pose.pt

# 4. Suivre l'avancement
./remote/status.sh        # etat + dernieres lignes de log
./remote/status.sh -f     # log en direct (Ctrl-C pour quitter)

# 5. Recuperer les resultats (best.pt, courbes, metriques)
./remote/fetch_results.sh
```

Apres recuperation, le meilleur modele est dans
`runs/pose/maize_stem/weights/best.pt` et peut etre utilise localement :

```bash
python src/predict.py \
  --weights runs/pose/maize_stem/weights/best.pt \
  --source mes_images/ --save
```

## Notes
- **GPU Blackwell (RTX 50xx)** : PyTorch doit venir de l'index `cu128`
  (configure dans `config.sh`). Les builds cu121/cu124 ne fonctionnent pas.
- L'entrainement tourne via `nohup` ; le PID est dans `runs/train.pid`,
  le log dans `runs/train.log`.
- `sync.sh` n'envoie pas `dataset/` (regenere sur le serveur), ni `runs/`,
  ni le venv local.
