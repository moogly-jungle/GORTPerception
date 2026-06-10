"""Inference : detecte les tiges de mais sur de nouvelles images.

Affiche / sauvegarde les boites + le keypoint de tige, et imprime les
coordonnees de chaque tige detectee.

Usage :
    python src/predict.py --weights runs/pose/maize_stem/weights/best.pt \
        --source chemin/vers/image_ou_dossier --conf 0.25 --save
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "0"
    return "cpu"


def main() -> None:
    parser = argparse.ArgumentParser(description="Detection des tiges de mais")
    parser.add_argument("--weights", required=True, help="chemin vers best.pt")
    parser.add_argument("--source", required=True, help="image, dossier ou glob")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--save", action="store_true", help="sauver les images annotees")
    args = parser.parse_args()

    device = pick_device(args.device)
    model = YOLO(args.weights)

    results = model.predict(
        source=args.source,
        conf=args.conf,
        device=device,
        save=args.save,
    )

    for res in results:
        name = Path(res.path).name
        n = 0 if res.keypoints is None else len(res.keypoints)
        print(f"\n{name} : {n} tige(s) detectee(s)")
        if res.keypoints is None or res.boxes is None:
            continue
        kpts = res.keypoints.data  # (N, 1, 3)
        confs = res.boxes.conf
        for i in range(len(kpts)):
            x, y, v = kpts[i, 0].tolist()
            print(f"  tige {i + 1}: x={x:.1f}, y={y:.1f}  (conf={confs[i]:.2f})")


if __name__ == "__main__":
    main()
