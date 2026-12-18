import json
import platform
import statistics

import cv2

from .dataset import DATASETS, ROOT, images, resolved_yaml
from .inference import load_model, predict


def main():
    for task in DATASETS:
        files = images(task, "test")
        predict(task, cv2.imread(str(files[0])))  # warm-up, not measured
        times = [predict(task, cv2.imread(str(f)))["time_ms"] for f in files]

        load_model.cache_clear()
        result = load_model(task).val(data=str(resolved_yaml(task)), split="test",
                                      project=str(ROOT / "runs"), name=f"{task}_test",
                                      exist_ok=True)
        load_model.cache_clear()
        metrics = {
            "map50": float(result.box.map50),
            "map50_95": float(result.box.map),
            "mean_time_ms": statistics.mean(times),
            "median_time_ms": statistics.median(times),
            "machine": f"{platform.system()} {platform.machine()} {platform.processor()}",
        }
        out = ROOT / "results" / task
        out.mkdir(parents=True, exist_ok=True)
        (out / "detection.json").write_text(json.dumps(metrics, indent=2))
        print(task, metrics)


if __name__ == "__main__":
    main()
