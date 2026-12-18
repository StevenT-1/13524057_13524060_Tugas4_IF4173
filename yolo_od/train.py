"""Fine-tune a general pretrained YOLO model. Usage: python -m yolo_od.train rps"""
import argparse
import shutil

import yaml
from ultralytics import YOLO

from .dataset import DATASETS, ROOT, resolved_yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=DATASETS)
    parser.add_argument("--epochs", type=int, help="override the config value")
    parser.add_argument("--device", help="e.g. 0, cpu or mps")
    args = parser.parse_args()

    config = yaml.safe_load((ROOT / "configs" / f"{args.task}.yaml").read_text())
    weights = config.pop("model")
    if args.epochs:
        config["epochs"] = args.epochs
    if args.device:
        config["device"] = args.device

    model = YOLO(weights)
    model.train(data=str(resolved_yaml(args.task)), project=str(ROOT / "runs"),
                name=args.task, exist_ok=True, **config)

    run = model.trainer.save_dir
    out = ROOT / "models" / args.task
    out.mkdir(parents=True, exist_ok=True)
    for name in ("weights/best.pt", "args.yaml", "results.csv", "results.png"):
        source = run / name
        if source.exists():
            shutil.copy(source, out / source.name)
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
