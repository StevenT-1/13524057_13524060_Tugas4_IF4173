import json

import cv2

from .dataset import DATASETS, images, true_class
from .inference import THRESHOLDS, predict

IOU = 0.7


def main():
    saved = {}
    for task in DATASETS:
        rows = []
        for path in images(task, "val"):
            found = predict(task, cv2.imread(str(path)), conf=0.01, iou=IOU)["detections"]
            top = found[0] if found else None
            correct = top is not None and top["class_id"] == true_class(path)
            rows.append((top["confidence"] if top else 0.0, correct))
        grid = [i / 100 for i in range(5, 95, 5)]
        score = {c: sum(ok and s >= c for s, ok in rows) / len(rows) for c in grid}
        best = max(grid, key=lambda c: (score[c], c))
        saved[task] = {"conf": best, "iou": IOU}
        print(f"{task}: conf={best} val accuracy={score[best]:.4f}")
    THRESHOLDS.write_text(json.dumps(saved, indent=2))


if __name__ == "__main__":
    main()
