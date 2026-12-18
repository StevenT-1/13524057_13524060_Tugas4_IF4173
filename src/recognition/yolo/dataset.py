import sys
from pathlib import Path

import yaml

from recognition import PROJECT_ROOT
from recognition.dataset import ROOTS, class_names

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def split_dir(task, split):
    """Find the image folder of a split ('train', 'val' or 'test')."""
    base = ROOTS[task]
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


def resolved_yaml(task, *, include_test=True):
    splits = ("train", "val", "test") if include_test else ("train", "val")
    config = {split: str(split_dir(task, split)) for split in splits}
    config["names"] = class_names(task)
    name = f"{task}_data.yaml" if include_test else f"{task}_valid.yaml"
    out = PROJECT_ROOT / "runs" / name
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
    for name in sys.argv[1:] or ROOTS:
        check(name)
