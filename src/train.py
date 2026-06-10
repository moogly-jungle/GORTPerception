"""Entrainement YOLO-pose pour la detection des tiges de mais.

Optimise pour Mac Apple Silicon (device=mps). Bascule sur CPU si MPS absent.

Usage :
    python src/train.py --data dataset/data.yaml --model yolo26n-pose.pt --epochs 100

Pour un test rapide (verifier que tout fonctionne) :
    python src/train.py --epochs 3 --imgsz 320
"""
from __future__ import annotations

import argparse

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
    parser = argparse.ArgumentParser(description="Entrainement YOLO-pose (tiges de mais)")
    parser.add_argument("--data", default="dataset/data.yaml")
    parser.add_argument("--model", default="yolo26n-pose.pt", help="modele de base pre-entraine")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="auto", help="auto|mps|cpu|0")
    parser.add_argument("--name", default="maize_stem")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    device = pick_device(args.device)
    print(f"Device utilise : {device}")

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        name=args.name,
        workers=args.workers,
        # La tige est un petit objet -> on conserve une augmentation raisonnable.
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,
    )


if __name__ == "__main__":
    main()
