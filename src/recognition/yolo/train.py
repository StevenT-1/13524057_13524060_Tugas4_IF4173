"""Fine-tune a general pretrained YOLO model. Usage: python -m recognition.yolo.train rps"""
import argparse
import shutil

import yaml
from ultralytics import YOLO

from recognition import PROJECT_ROOT
from recognition.dataset import ROOTS

from .dataset import resolved_yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=ROOTS)
    parser.add_argument("--epochs", type=int, help="override the config value")
    parser.add_argument("--device", help="e.g. 0, cpu or mps")
    args = parser.parse_args()

    config = yaml.safe_load((PROJECT_ROOT / "configs" / f"{args.task}.yaml").read_text())
    weights = config.pop("model")
    if args.epochs:
        config["epochs"] = args.epochs
    if args.device:
        config["device"] = args.device

    model = YOLO(weights)
    model.train(data=str(resolved_yaml(args.task)), project=str(PROJECT_ROOT / "runs"),
                name=args.task, exist_ok=True, **config)

    run = model.trainer.save_dir
    out = PROJECT_ROOT / "models" / args.task
    out.mkdir(parents=True, exist_ok=True)
    for name in ("weights/best.pt", "args.yaml", "results.csv", "results.png"):
        source = run / name
        if source.exists():
            shutil.copy(source, out / source.name)
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
