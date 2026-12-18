"""Read images and check dataset membership before training or evaluation."""

import csv
from collections import Counter

import cv2 as cv
import yaml

from recognition import PROJECT_ROOT

DATA = PROJECT_ROOT / "IF4073-Tugas4-Dataset"
ROOTS = {"rps": DATA / "rock-paper-scissors", "cards": DATA / "playing-cards"}

# Official IDs follow alphabetical order, including 10 before 2.
RANKS = "10 2 3 4 5 6 7 8 9 A J K Q".split()
LABELS = {
    "rps": ("paper", "rock", "scissors"),
    "cards": tuple(rank + suit for rank in RANKS for suit in "CDHS"),
}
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


def class_names(task):
    """Check the dataset's class IDs against the fitted models' label order."""
    raw = yaml.safe_load((ROOTS[task] / "data.yaml").read_text(encoding="utf-8"))["names"]
    if isinstance(raw, dict):
        if set(raw) != set(range(len(raw))):
            raise ValueError(f"Unexpected {task} class IDs")
        raw = [raw[i] for i in range(len(raw))]
    if tuple(raw) != LABELS[task]:
        raise ValueError(f"Unexpected {task} class order")
    return raw


def official_samples(task, split):
    labels = class_names(task)
    directory = ROOTS[task] / split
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
