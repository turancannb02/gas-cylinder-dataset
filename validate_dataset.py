"""Check a YOLO detection dataset for common data problems and print a summary.

Usage:
    python validate_dataset.py --data dataset/dataset.yaml --manifest manifest.csv

Errors mean the data is broken: the script exits with code 1.
Warnings need a human look: they do not change the exit code.
"""
import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import yaml
from PIL import Image

IMAGE_TYPES = {".jpg", ".jpeg", ".png"}
EXIF_ORIENTATION = 274
EDGE_TOLERANCE = 1e-5     # label files are rounded to 6 decimals
MODEL_INPUT = 640         # long side of the image at training time
MIN_BOX_PX = 10           # same limit as in the labeling guideline
DUPLICATE_IOU = 0.9
SIMILAR_HASH_BITS = 6     # out of 64

CHECKS = {
    "missing_label": "ERROR", "orphan_label": "ERROR", "corrupt_image": "ERROR",
    "malformed_line": "ERROR", "unknown_class": "ERROR", "out_of_range": "ERROR",
    "non_positive_size": "ERROR", "box_outside_image": "ERROR",
    "not_in_manifest": "ERROR", "missing_image": "ERROR",
    "forgotten_label": "ERROR", "unexpected_box": "ERROR",
    "exif_rotation": "WARNING", "tiny_box": "WARNING", "duplicate_box": "WARNING",
    "near_duplicate": "WARNING", "split_leakage": "WARNING",
}


class Issue(NamedTuple):
    code: str
    where: str
    message: str


class Item(NamedTuple):
    """One image with everything the later checks need."""
    split: str
    name: str
    boxes: list
    hash: int | None


def read_image(path, where, issues):
    """Return (size, hash), or (None, None) if the file is broken."""
    try:
        with Image.open(path) as img:
            img.load()  # decode every pixel: verify() misses files that are cut off
            if img.getexif().get(EXIF_ORIENTATION, 1) != 1:
                issues.append(Issue("exif_rotation", where, "viewers rotate this image, boxes may be shifted"))
            # Difference hash: is each pixel brighter than its right neighbour?
            small = img.convert("L").resize((9, 8))
            pixels = [[small.getpixel((x, y)) for x in range(9)] for y in range(8)]
            bits = "".join("1" if row[x] > row[x + 1] else "0" for row in pixels for x in range(8))
            return img.size, int(bits, 2)
    except (OSError, SyntaxError, ValueError) as error:
        issues.append(Issue("corrupt_image", where, str(error)))
        return None, None


def read_boxes(path, where, class_ids, issues):
    """Return valid boxes as (line number, class, x, y, w, h). An empty file is a negative image."""
    boxes = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        at = f"{where}:{number}"
        parts = line.split()
        try:
            class_id = int(parts[0])
            x, y, w, h = (float(v) for v in parts[1:])
            if not all(math.isfinite(v) for v in (x, y, w, h)):
                raise ValueError
        except ValueError:
            issues.append(Issue("malformed_line", at, f"expected 'class x y w h', got '{line}'"))
            continue
        if class_id not in class_ids:
            issues.append(Issue("unknown_class", at, f"class {class_id} is not in the yaml file"))
        if w <= 0 or h <= 0:
            issues.append(Issue("non_positive_size", at, f"width {w}, height {h}"))
        elif not all(0 <= v <= 1 for v in (x, y, w, h)):
            issues.append(Issue("out_of_range", at, f"{x} {y} {w} {h} is not within [0, 1]"))
        else:
            # Center and size can both be valid while the box still leaves the image.
            overhang = max(w / 2 - x, x + w / 2 - 1, h / 2 - y, y + h / 2 - 1)
            if overhang > EDGE_TOLERANCE:
                issues.append(Issue("box_outside_image", at, f"box leaves the image by {overhang:.1%}"))
            boxes.append((number, class_id, x, y, w, h))
    return boxes


def iou(a, b):
    """Shared area divided by combined area of two (x, y, w, h) boxes."""
    (ax, ay, aw, ah), (bx, by, bw, bh) = a, b
    width = min(ax + aw / 2, bx + bw / 2) - max(ax - aw / 2, bx - bw / 2)
    height = min(ay + ah / 2, by + bh / 2) - max(ay - ah / 2, by - bh / 2)
    shared = max(width, 0) * max(height, 0)
    return shared / (aw * ah + bw * bh - shared)


def check_box_sizes(boxes, size, where, issues):
    width, height = size
    scale = MODEL_INPUT / max(size)
    for i, (number, _, x, y, w, h) in enumerate(boxes):
        short_side = min(w * width, h * height) * scale
        if short_side < MIN_BOX_PX:
            issues.append(Issue("tiny_box", f"{where}:{number}",
                                f"short side {short_side:.1f} px at {MODEL_INPUT} (min {MIN_BOX_PX})"))
        for other in boxes[:i]:
            overlap = iou((x, y, w, h), other[2:])
            if overlap > DUPLICATE_IOU:
                issues.append(Issue("duplicate_box", f"{where}:{number}",
                                    f"IoU {overlap:.2f} with line {other[0]}"))


def check_similar_images(items, issues):
    hashed = [item for item in items if item.hash is not None]
    for i, a in enumerate(hashed):
        for b in hashed[:i]:
            bits = (a.hash ^ b.hash).bit_count()
            if bits <= SIMILAR_HASH_BITS:
                code = "near_duplicate" if a.split == b.split else "split_leakage"
                issues.append(Issue(code, f"{a.split}/{a.name}",
                                    f"looks like {b.split}/{b.name} ({bits} of 64 bits differ)"))


def check_manifest(items, path, issues):
    with path.open(newline="", encoding="utf-8") as f:
        rows = {row["filename"]: row for row in csv.DictReader(f)}
    scene_splits = defaultdict(set)
    for item in items:
        where = f"{item.split}/{item.name}"
        row = rows.pop(item.name, None)
        if row is None:
            issues.append(Issue("not_in_manifest", where, "no source or licence recorded"))
            continue
        scene_splits[row["scene_group"]].add(item.split)
        # An empty label file is valid YOLO, so only the manifest can reveal a forgotten one.
        if row["is_negative"] == "no" and not item.boxes:
            issues.append(Issue("forgotten_label", where, "manifest says it has cylinders, but there is no valid box"))
        if row["is_negative"] == "yes" and item.boxes:
            issues.append(Issue("unexpected_box", where, "manifest says there is no cylinder, but there are boxes"))
    for name in rows:
        issues.append(Issue("missing_image", name, "in the manifest, but not in the dataset"))
    for scene, splits in scene_splits.items():
        if len(splits) > 1:
            issues.append(Issue("split_leakage", f"scene {scene}", "same scene in train and val"))


def validate(yaml_path, manifest_path=None):
    """Run all checks. Return (items, issues)."""
    config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    names = config["names"]
    class_ids = set(names) if isinstance(names, dict) else set(range(len(names)))
    root = yaml_path.parent / config.get("path", "")
    items, issues = [], []

    for split in ("train", "val"):
        image_dir = root / config[split]
        label_dir = root / config[split].replace("images", "labels", 1)
        for folder in (image_dir, label_dir):
            if not folder.is_dir():
                raise SystemExit(f"folder not found: {folder}")
        images = {p.stem: p for p in sorted(image_dir.iterdir()) if p.suffix.lower() in IMAGE_TYPES}
        labels = {p.stem: p for p in sorted(label_dir.glob("*.txt"))}

        for stem in sorted(labels.keys() - images.keys()):
            issues.append(Issue("orphan_label", f"{split}/{stem}.txt", "label file without an image"))
        for stem, image_path in images.items():
            size, image_hash = read_image(image_path, f"{split}/{image_path.name}", issues)
            boxes = []
            if stem not in labels:
                issues.append(Issue("missing_label", f"{split}/{image_path.name}", "image without a label file"))
            else:
                where = f"{split}/{stem}.txt"
                boxes = read_boxes(labels[stem], where, class_ids, issues)
                if size:
                    check_box_sizes(boxes, size, where, issues)
            items.append(Item(split, image_path.name, boxes, image_hash))

    check_similar_images(items, issues)
    if manifest_path:
        check_manifest(items, manifest_path, issues)
    return items, issues


def print_report(items, issues):
    print("DATASET SUMMARY")
    print(f"{'':8}{'images':>8}{'positive':>10}{'negative':>10}{'boxes':>8}")
    for split in ("train", "val", "total"):
        part = [i for i in items if split in (i.split, "total")]
        positive = sum(bool(i.boxes) for i in part)
        print(f"{split:8}{len(part):8}{positive:10}{len(part) - positive:10}{sum(len(i.boxes) for i in part):8}")
    for severity in ("ERROR", "WARNING"):
        found = [i for i in issues if CHECKS[i.code] == severity]
        print(f"\n{severity}S: {len(found)}")
        for issue in found:
            print(f"  {issue.code:18} {issue.where}  {issue.message}")


def main():
    parser = argparse.ArgumentParser(description="Check a YOLO detection dataset.")
    parser.add_argument("--data", type=Path, required=True, help="path to dataset.yaml")
    parser.add_argument("--manifest", type=Path, help="path to manifest.csv (optional)")
    args = parser.parse_args()

    items, issues = validate(args.data, args.manifest)
    print_report(items, issues)
    failed = any(CHECKS[i.code] == "ERROR" for i in issues)
    print(f"\nRESULT: {'FAIL' if failed else 'PASS'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
