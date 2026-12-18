"""Turn the selected raw images into the final dataset images.

Reads filename, raw_name, split, is_negative and crop from manifest.csv.
Run this BEFORE labeling: rotating or cropping later would shift the boxes.

Usage (from the repo root):
    python tools/prepare_images.py
"""
import csv
from pathlib import Path

from PIL import Image, ImageOps

MAX_SIDE = 1920

with open("manifest.csv", newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

for row in rows:
    if not row["filename"] or row["split"] not in ("train", "val"):
        raise SystemExit(f"{row['raw_name']}: filename or split is missing in manifest.csv")

for row in rows:
    with Image.open(Path("raw", row["raw_name"])) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")  # apply the rotation stored by the camera
    if row["crop"]:
        # crop = left top right bottom, as fractions of the image size
        left, top, right, bottom = (float(v) for v in row["crop"].split())
        w, h = img.size
        img = img.crop((round(left * w), round(top * h), round(right * w), round(bottom * h)))
    img.thumbnail((MAX_SIDE, MAX_SIDE))  # only ever makes images smaller
    img.save(Path("dataset/images", row["split"], row["filename"]), quality=95)

    if row["is_negative"] == "yes":
        # Negatives get an empty label file. Positives get none, so a forgotten label stays visible.
        Path("dataset/labels", row["split"], row["filename"]).with_suffix(".txt").touch()
    print(f"{row['raw_name']} -> {row['split']}/{row['filename']}  {img.size[0]}x{img.size[1]}")
