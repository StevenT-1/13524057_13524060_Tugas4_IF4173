import csv

import cv2

from .dataset import DATASETS, ROOT, split_dir
from .inference import draw, predict

LIMIT = 6


def main():
    for task in DATASETS:
        results = ROOT / "results" / task
        with open(results / "predictions.csv", newline="") as file:
            rows = list(csv.DictReader(file))
        groups = {
            "correct": [r for r in rows if r["actual"] == r["predicted"]],
            "wrong": [r for r in rows if r["predicted"] not in (r["actual"], "none")],
            "missed": [r for r in rows if r["predicted"] == "none"],
        }
        for group, items in groups.items():
            folder = results / "samples" / group
            folder.mkdir(parents=True, exist_ok=True)
            for row in items[:LIMIT]:
                image = cv2.imread(str(split_dir(task, "test") / row["image"]))
                found = predict(task, image)["detections"]
                name = f"{row['actual']}_as_{row['predicted']}_{row['image']}"
                cv2.imwrite(str(folder / name), draw(image, found))
            print(f"{task} {group}: {len(items)}")


if __name__ == "__main__":
    main()
