"""Convertit les datasets CVAT (for images 1.1) en dataset YOLO-pose.

Objectif : detecter la TIGE de chaque plant de mais.
- 1 classe : `maize`
- 1 keypoint : la base de la tige (point `root` ou `1` selon le projet)
- la boite englobante est calculee a partir de tous les points du squelette
  (avec une marge), ce qui donne l'emprise du plant autour de la tige.

Entree  : les archives .zip CVAT presentes dans DataSetTag/maize/
Sortie  : dataset/  au format YOLO-pose (images/ + labels/ + data.yaml)

Usage :
    python src/prepare_dataset.py \
        --zips DataSetTag/maize \
        --out dataset \
        --val-ratio 0.2 \
        --pad 0.08 \
        --min-box 36
"""
from __future__ import annotations

import argparse
import hashlib
import io
import re
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

# Noms de sous-points consideres comme "base de la tige" selon les projets.
STEM_POINT_NAMES = {"root", "1"}

IMAGE_PREFIX_RE = re.compile(r"[^A-Za-z0-9._-]")


def log(msg: str) -> None:
    print(msg, flush=True)


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def parse_points(attr: str) -> list[tuple[float, float]]:
    """Parse l'attribut CVAT `points="x1,y1;x2,y2;..."`."""
    coords: list[tuple[float, float]] = []
    for chunk in attr.strip().split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        x_str, y_str = chunk.split(",")
        coords.append((float(x_str), float(y_str)))
    return coords


class Instance:
    """Un plant : une tige (keypoint) + une boite englobante."""

    def __init__(self) -> None:
        self.all_points: list[tuple[float, float]] = []
        self.stem: tuple[float, float] | None = None
        self.stem_occluded: bool = False

    def add_point(self, x: float, y: float, name: str, outside: bool, occluded: bool) -> None:
        if not outside:
            self.all_points.append((x, y))
        if name.lower() in STEM_POINT_NAMES:
            # On garde la position meme si occluded ; on ignore seulement "outside".
            if not outside:
                self.stem = (x, y)
                self.stem_occluded = occluded

    def is_valid(self) -> bool:
        return len(self.all_points) > 0

    def to_yolo_line(self, img_w: int, img_h: int, pad_ratio: float, min_box: float) -> str | None:
        if not self.is_valid():
            return None

        xs = [p[0] for p in self.all_points]
        ys = [p[1] for p in self.all_points]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)

        # Marge proportionnelle a la plus grande dimension de l'image.
        pad = pad_ratio * max(img_w, img_h)
        x_min -= pad
        y_min -= pad
        x_max += pad
        y_max += pad

        # Taille minimale (utile quand un seul point est visible).
        if (x_max - x_min) < min_box:
            cx = (x_min + x_max) / 2.0
            x_min, x_max = cx - min_box / 2.0, cx + min_box / 2.0
        if (y_max - y_min) < min_box:
            cy = (y_min + y_max) / 2.0
            y_min, y_max = cy - min_box / 2.0, cy + min_box / 2.0

        x_min = clamp(x_min, 0, img_w)
        x_max = clamp(x_max, 0, img_w)
        y_min = clamp(y_min, 0, img_h)
        y_max = clamp(y_max, 0, img_h)

        bw = x_max - x_min
        bh = y_max - y_min
        if bw <= 1 or bh <= 1:
            return None

        cx = (x_min + x_max) / 2.0 / img_w
        cy = (y_min + y_max) / 2.0 / img_h
        nw = bw / img_w
        nh = bh / img_h

        # Keypoint tige.
        if self.stem is not None:
            sx = clamp(self.stem[0], 0, img_w) / img_w
            sy = clamp(self.stem[1], 0, img_h) / img_h
            vis = 1 if self.stem_occluded else 2
        else:
            # Pas de point de tige explicite : on utilise le centre de la boite,
            # visibilite 0 (non annote).
            sx, sy, vis = cx, cy, 0

        return f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f} {sx:.6f} {sy:.6f} {vis}"


def iter_images(xml_bytes: bytes):
    """Itere sur les <image> du XML CVAT en mode streaming."""
    root = ET.fromstring(xml_bytes)
    for img in root.findall("image"):
        yield img


def build_instances(img_el) -> list[Instance]:
    instances: list[Instance] = []
    for skel in img_el.findall("skeleton"):
        inst = Instance()
        for pt in skel.findall("points"):
            name = pt.get("label", "")
            outside = pt.get("outside", "0") == "1"
            occluded = pt.get("occluded", "0") == "1"
            coords = parse_points(pt.get("points", ""))
            if not coords:
                continue
            x, y = coords[0]
            inst.add_point(x, y, name, outside, occluded)
        if inst.is_valid():
            instances.append(inst)
    return instances


def safe_name(project_tag: str, image_name: str) -> str:
    base = Path(image_name).name  # retire images/default/
    base = IMAGE_PREFIX_RE.sub("_", base)
    return f"{project_tag}_{base}"


def split_for(base_image_name: str, val_ratio: float) -> str:
    """Split deterministe par nom d'image de base (sans le prefixe projet),
    pour que des doublons inter-projets tombent dans le meme sous-ensemble."""
    h = hashlib.md5(base_image_name.encode("utf-8")).hexdigest()
    frac = int(h[:8], 16) / 0xFFFFFFFF
    return "val" if frac < val_ratio else "train"


def project_tag(zip_path: Path) -> str:
    m = re.search(r"project_(\d+)", zip_path.name)
    return f"p{m.group(1)}" if m else zip_path.stem[:6]


def main() -> int:
    parser = argparse.ArgumentParser(description="CVAT -> YOLO-pose (tiges de mais)")
    parser.add_argument("--zips", default="DataSetTag/maize", help="dossier contenant les .zip CVAT")
    parser.add_argument("--out", default="dataset", help="dossier de sortie YOLO")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--pad", type=float, default=0.08, help="marge boite (ratio de la dim max)")
    parser.add_argument("--min-box", type=float, default=36.0, help="taille mini de boite en px")
    args = parser.parse_args()

    zips_dir = Path(args.zips)
    out_dir = Path(args.out)
    zip_files = sorted(zips_dir.glob("*.zip"))
    if not zip_files:
        log(f"Aucune archive .zip trouvee dans {zips_dir}")
        return 1

    for sub in ["images/train", "images/val", "labels/train", "labels/val"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    stats = {
        "images": 0,
        "instances": 0,
        "stems": 0,
        "train": 0,
        "val": 0,
        "skipped_no_image": 0,
    }
    written_images: set[str] = set()

    for zip_path in zip_files:
        tag = project_tag(zip_path)
        log(f"== {zip_path.name}  (tag={tag}) ==")
        with zipfile.ZipFile(zip_path) as zf:
            names = zf.namelist()
            image_members = {Path(n).name: n for n in names if n.startswith("images/")}
            xml_member = next((n for n in names if n.endswith("annotations.xml")), None)
            if xml_member is None:
                log("  !! pas d'annotations.xml, ignore")
                continue
            xml_bytes = zf.read(xml_member)

            for img_el in iter_images(xml_bytes):
                image_name = img_el.get("name", "")
                img_w = int(img_el.get("width", "0"))
                img_h = int(img_el.get("height", "0"))
                if img_w <= 0 or img_h <= 0:
                    continue

                instances = build_instances(img_el)
                if not instances:
                    continue

                base_name = Path(image_name).name
                member = image_members.get(base_name)
                if member is None:
                    stats["skipped_no_image"] += 1
                    continue

                out_name = safe_name(tag, image_name)
                if out_name in written_images:
                    continue  # deja ecrit (doublon strict)

                subset = split_for(base_name, args.val_ratio)

                lines: list[str] = []
                for inst in instances:
                    line = inst.to_yolo_line(img_w, img_h, args.pad, args.min_box)
                    if line is None:
                        continue
                    lines.append(line)
                    stats["instances"] += 1
                    if inst.stem is not None:
                        stats["stems"] += 1
                if not lines:
                    continue

                # Ecrit l'image.
                img_out = out_dir / "images" / subset / out_name
                with zf.open(member) as src, open(img_out, "wb") as dst:
                    dst.write(src.read())

                # Ecrit le label.
                label_out = out_dir / "labels" / subset / (Path(out_name).stem + ".txt")
                label_out.write_text("\n".join(lines) + "\n", encoding="utf-8")

                written_images.add(out_name)
                stats["images"] += 1
                stats[subset] += 1

    # data.yaml
    data_yaml = out_dir / "data.yaml"
    data_yaml.write_text(
        "# Genere par prepare_dataset.py\n"
        f"path: {out_dir.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n\n"
        "kpt_shape: [1, 3]   # 1 keypoint (tige), 3 valeurs (x, y, visibilite)\n"
        "flip_idx: [0]\n\n"
        "names:\n"
        "  0: maize\n",
        encoding="utf-8",
    )

    log("\n=== Resume ===")
    log(f" images ecrites : {stats['images']}  (train={stats['train']}, val={stats['val']})")
    log(f" instances      : {stats['instances']}")
    log(f" tiges annotees : {stats['stems']}")
    log(f" images sans fichier image : {stats['skipped_no_image']}")
    log(f" data.yaml      : {data_yaml}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
