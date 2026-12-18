"""Draw the numbered label boxes on the images, for review by eye.

The number is the line number in the label file. Output: raw/review/

Usage (from the repo root):
    python tools/draw_labels.py                    # all labeled images
    python tools/draw_labels.py img_003 img_019    # only these
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw

MAX_SIDE = 1600
COLORS = ["#FF3B30", "#00C2FF", "#FFD60A", "#34C759", "#FF2DD4", "#FF9500"]

wanted = set(sys.argv[1:])
out = Path("raw/review")
out.mkdir(parents=True, exist_ok=True)

for label_file in sorted(Path("dataset/labels").glob("*/*.txt")):
    lines = label_file.read_text(encoding="utf-8").split("\n")
    if (wanted and label_file.stem not in wanted) or not any(lines):
        continue
    with Image.open(Path("dataset/images", label_file.parent.name, label_file.stem + ".jpg")) as img:
        img = img.convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    draw = ImageDraw.Draw(img)
    w, h = img.size
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        _, cx, cy, bw, bh = (float(v) for v in line.split())
        left, top, right, bottom = (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h
        color = COLORS[(number - 1) % len(COLORS)]
        draw.rectangle((left, top, right, bottom), outline=color, width=3)
        tag = (max(left, 0), max(top, 0))
        draw.rectangle(draw.textbbox(tag, f" {number} ", font_size=24), fill=color)
        draw.text(tag, f" {number} ", fill="black", font_size=24)
    img.save(out / f"{label_file.stem}.jpg", quality=90)
    print(out / f"{label_file.stem}.jpg")
