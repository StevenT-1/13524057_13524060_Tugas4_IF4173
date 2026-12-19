"""Translate official split names and paths for Ultralytics."""

import yaml

from recognition import PROJECT_ROOT
from recognition.dataset import ROOTS, class_names


def resolved_yaml(task, *, include_test=True):
    splits = ("train", "val", "test") if include_test else ("train", "val")
    config = {}
    for split in splits:
        folder = "valid" if split == "val" else split
        path = ROOTS[task] / folder / "images"
        if not path.is_dir():
            raise FileNotFoundError(f"Missing image directory: {path}")
        config[split] = str(path)
    config["names"] = class_names(task)
    name = f"{task}_data.yaml" if include_test else f"{task}_valid.yaml"
    out = PROJECT_ROOT / "runs" / name
    out.parent.mkdir(exist_ok=True)
    out.write_text(yaml.safe_dump(config))
    return out
