"""Prove that every check in validate_dataset.py works.

For each check: copy the clean dataset, plant one mistake, run the validator
and confirm that the new report contains this mistake.

Usage (from the repo root):
    python tests/make_broken_dataset.py
"""
import csv
import shutil
import sys
import tempfile
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from validate_dataset import CHECKS, validate  # noqa: E402

with open(REPO / "manifest.csv", newline="", encoding="utf-8") as f:
    ROWS = list(csv.DictReader(f))
POSITIVE = next(r["filename"] for r in ROWS if r["split"] == "train" and r["is_negative"] == "no")
ROW = next(r for r in ROWS if r["filename"] == POSITIVE)
VAL_IMAGE = next(r["filename"] for r in ROWS if r["split"] == "val")
NEGATIVE = next(r["filename"] for r in ROWS if r["split"] == "train" and r["is_negative"] == "yes")


def image(root, name=POSITIVE, split="train"):
    return root / "dataset/images" / split / name


def label(root, name=POSITIVE, split="train"):
    return (root / "dataset/labels" / split / name).with_suffix(".txt")


def replace_first_line(root, text):
    lines = label(root).read_text().splitlines()
    label(root).write_text("\n".join([text] + lines[1:]) + "\n")


def add_line(root, text):
    with label(root).open("a") as f:
        f.write(text + "\n")


def cut_file(root):
    data = image(root).read_bytes()
    image(root).write_bytes(data[:len(data) // 2])


def add_rotation_tag(root):
    exif = Image.Exif()
    exif[274] = 6
    with Image.open(image(root)) as img:
        img.load()
        img.save(image(root), exif=exif)


def add_unlisted_image(root):
    Image.effect_noise((800, 600), 90).convert("RGB").save(image(root, "new.jpg"))
    shutil.copy(label(root), label(root, "new.jpg"))


def remove_image_and_label(root):
    image(root).unlink()
    label(root).unlink()


def edit_manifest(root, name, **values):
    rows = [{**row, **values} if row["filename"] == name else row for row in ROWS]
    with open(root / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(ROWS[0]))
        writer.writeheader()
        writer.writerows(rows)


def add_smaller_copy(root):
    """Add a resized copy of a train image, listed in the manifest as a new scene."""
    with Image.open(image(root)) as img:
        img.resize((img.width // 2, img.height // 2)).save(image(root, "copy.jpg"))
    shutil.copy(label(root), label(root, "copy.jpg"))
    with open(root / "manifest.csv", "a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, list(ROWS[0])).writerow({**ROW, "filename": "copy.jpg", "scene_group": "copy"})


PLANT = {
    "missing_label": lambda r: label(r).unlink(),
    "orphan_label": lambda r: label(r, "nothing.jpg").write_text(""),
    "corrupt_image": cut_file,
    "malformed_line": lambda r: replace_first_line(r, "0 0.5 0.5 0.2"),
    "unknown_class": lambda r: replace_first_line(r, "7 0.5 0.5 0.2 0.2"),
    "out_of_range": lambda r: replace_first_line(r, "0 1.3 0.5 0.2 0.2"),
    "non_positive_size": lambda r: replace_first_line(r, "0 0.5 0.5 0 0.2"),
    "box_outside_image": lambda r: replace_first_line(r, "0 0.95 0.5 0.2 0.2"),
    "not_in_manifest": add_unlisted_image,
    "missing_image": remove_image_and_label,
    "incomplete_manifest": lambda r: edit_manifest(r, POSITIVE, license=""),
    "wrong_split": lambda r: edit_manifest(r, POSITIVE, split="val"),
    "forgotten_label": lambda r: label(r).write_text(""),
    "unexpected_box": lambda r: label(r, NEGATIVE).write_text("0 0.5 0.5 0.2 0.2\n"),
    "exif_rotation": add_rotation_tag,
    "tiny_box": lambda r: add_line(r, "0 0.5 0.5 0.005 0.005"),
    "duplicate_box": lambda r: add_line(r, label(r).read_text().splitlines()[0]),
    "near_duplicate": add_smaller_copy,
    "split_leakage": lambda r: edit_manifest(r, VAL_IMAGE, scene_group=ROW["scene_group"]),
}


def find_issues(root):
    return set(validate(root / "dataset/dataset.yaml", root / "manifest.csv")[1])


def main():
    if PLANT.keys() != CHECKS.keys():
        raise SystemExit(f"checks without a planted mistake: {CHECKS.keys() ^ PLANT.keys()}")
    known = find_issues(REPO)
    working = 0
    for code, plant in PLANT.items():
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(REPO / "dataset", root / "dataset")
            shutil.copy(REPO / "manifest.csv", root)
            plant(root)
            new = {issue.code for issue in find_issues(root) - known}
        working += code in new
        side_effects = ", ".join(sorted(new - {code}))
        print(f"{'found ' if code in new else 'MISSED'}  {CHECKS[code]:8} {code:20}"
              + (f" also: {side_effects}" if side_effects else ""))
    print(f"\n{working} of {len(CHECKS)} checks work")
    return 0 if working == len(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())