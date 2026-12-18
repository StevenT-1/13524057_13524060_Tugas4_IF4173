"""Read images and check dataset membership before training or evaluation."""

import csv
from collections import Counter
from pathlib import Path

import cv2 as cv

from recognition.classical import cards, rps

ROOT = Path("IF4073-Tugas4-Dataset")
ROOTS = {"rps": ROOT / "rock-paper-scissors", "cards": ROOT / "playing-cards"}
LABELS = {"rps": rps.LABELS, "cards": cards.LABELS}
PER_CLASS = {
    "rps": {"train": 161, "valid": 46, "test": 23},
    "cards": {"train": 70, "valid": 20, "test": 10},
}


def read_image(path):
    image = cv.imread(str(path), cv.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read {path}")
    return image


def load_annotations(directory, labels, per_class):
    """Check the whole split before decoding images and preserve CSV order."""
    with (directory / "annotations.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))

    # Count label pairs separately from the filename membership check.
    names = {row["filename"] for row in rows}
    expected = {(str(i), label): per_class for i, label in enumerate(labels)}
    counts = Counter((row["class_id"], row["class_name"]) for row in rows)
    files = {p.name for p in (directory / "images").iterdir() if p.is_file()}

    duplicate_names = len(names) != len(rows)
    if counts != expected or duplicate_names or names != files:
        raise ValueError(f"Unexpected {directory.name} membership or class mapping")

    return rows


def official_samples(task, split):
    labels = LABELS[task]
    root = ROOTS[task]

    # Both official files use a YAML list with one class per line.
    yaml = (root / "data.yaml").read_text(encoding="utf-8")
    _, _, names = yaml.partition("names:")
    class_order = tuple(
        line[2:] for line in names.splitlines() if line.startswith("- ")
    )
    if class_order != labels:
        raise ValueError(f"Unexpected {task} class order")

    directory = root / split
    rows = load_annotations(directory, labels, PER_CLASS[task][split])
    return directory / "images", rows


def additional_samples(task, directory):
    """Read one folder per class. Links must also stay outside the official data."""
    official = ROOTS[task].parent.resolve()

    def check_location(path):
        if path.resolve().is_relative_to(official):
            raise ValueError(
                f"Keep additional images outside the official dataset: {path}"
            )

    check_location(directory)
    rows = []
    for folder in sorted(directory.iterdir()):
        check_location(folder)
        if not folder.is_dir():
            continue
        if folder.name not in LABELS[task]:
            raise ValueError(f"Unknown class directory {folder}")

        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                continue
            check_location(path)
            name = path.relative_to(directory).as_posix()
            rows.append({"filename": name, "class_name": folder.name})

    if not rows:
        raise ValueError("Expected additional images under <directory>/<class>/")
    return rows
