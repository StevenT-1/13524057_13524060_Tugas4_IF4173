import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "IF4073-Tugas4-Dataset"
DATASETS = {
    "rps": DATA / "rock-paper-scissors",
    "cards": DATA / "playing-cards",
}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def class_names(task):
    raw = yaml.safe_load((DATASETS[task] / "data.yaml").read_text())["names"]
    return [raw[i] for i in sorted(raw)] if isinstance(raw, dict) else list(raw)


def split_dir(task, split):
    """Find the image folder of a split ('train', 'val' or 'test')."""
    base = DATASETS[task]
    folder = "valid" if split == "val" else split
    for path in (base / folder / "images", base / "images" / folder,
                 base / "images" / split):
        if path.is_dir():
            return path
    raise FileNotFoundError(f"No image folder for split '{split}' in {base}")


def images(task, split):
    return sorted(p for p in split_dir(task, split).iterdir()
                  if p.suffix.lower() in IMAGE_EXT)


def label_path(image):
    parts = list(image.parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


def true_class(image):
    return int(label_path(image).read_text().split()[0])


def resolved_yaml(task):
    config = {split: str(split_dir(task, split)) for split in ("train", "val", "test")}
    config["names"] = class_names(task)
    out = ROOT / "runs" / f"{task}_data.yaml"
    out.parent.mkdir(exist_ok=True)
    out.write_text(yaml.safe_dump(config))
    return out


def check(task):
    names = class_names(task)
    print(f"{task}: {len(names)} classes: {names}")
    for split in ("train", "val", "test"):
        files = images(task, split)
        missing = sum(not label_path(f).exists() for f in files)
        print(f"  {split}: {len(files)} images, {missing} missing labels")


if __name__ == "__main__":
    for name in sys.argv[1:] or DATASETS:
        check(name)
