"""Régénère la grille de prédictions de la section 9 et l'enregistre en PNG.

Usage:
    python scripts/export_predictions_grid.py [N_TOTAL]

Le PNG est écrit dans le dossier du dernier run (runs/pose/maize_stem*/).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / 'dataset'

N_TOTAL = int(sys.argv[1]) if len(sys.argv) > 1 else 100
PROJECTS = ['p7', 'p8', 'p9']

run_dirs = sorted((ROOT / 'runs/pose').glob('maize_stem*'),
                  key=lambda p: p.stat().st_mtime)
assert run_dirs, "Aucun run trouvé dans runs/pose/."
RUN_DIR = run_dirs[-1]

model = YOLO(str(RUN_DIR / 'weights' / 'best.pt'))

proj_imgs = {p: sorted((DATASET / 'images' / 'val').glob(f'{p}_*.jpg'))
             for p in PROJECTS}
n_all = sum(len(v) for v in proj_imgs.values())

val_images = []
for proj, imgs in proj_imgs.items():
    if not imgs:
        continue
    quota = min(max(1, round(N_TOTAL * len(imgs) / n_all)), len(imgs))
    step = len(imgs) / quota
    val_images.extend(imgs[int(i * step)] for i in range(quota))

print(f'{len(val_images)} images sélectionnées :',
      ', '.join(f'{p}={sum(1 for x in val_images if x.name.startswith(p + "_"))}'
                for p in PROJECTS))

preds = model.predict(source=[str(p) for p in val_images], conf=0.25, device='cpu')

ncols = 5
nrows = (len(preds) + ncols - 1) // ncols
fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.6 * nrows))
axes = axes.flatten()
for ax, res in zip(axes, preds):
    ax.imshow(res.plot()[:, :, ::-1])
    n = 0 if res.keypoints is None else len(res.keypoints)
    ax.set_title(f'{Path(res.path).name}\n{n} tige(s)', fontsize=7)
    ax.axis('off')
for ax in axes[len(preds):]:
    ax.axis('off')
plt.tight_layout()

# JPEG bonne qualité -> fichier net mais raisonnable (~4-5 Mo).
out = RUN_DIR / 'predictions_grid.jpg'
fig.savefig(out, dpi=130, bbox_inches='tight',
            pil_kwargs={'quality': 92, 'optimize': True})
print('Grille enregistrée dans :', out)
