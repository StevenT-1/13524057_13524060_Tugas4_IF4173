import json

from recognition.dataset import LABELS, ROOTS, read_image

from .dataset import images, true_class
from .recognizer import THRESHOLDS, YoloRecognizer

IOU = 0.7


def main():
    saved = {}
    for task in ROOTS:
        model = YoloRecognizer(task, LABELS[task], conf=0.01, iou=IOU)
        rows = []
        for path in images(task, "val"):
            found = model.predict(read_image(path)).predictions
            top = found[0] if found else None
            correct = top is not None and top.label == LABELS[task][true_class(path)]
            rows.append((top.confidence if top else 0.0, correct))
        grid = [i / 100 for i in range(5, 95, 5)]
        score = {c: sum(ok and s >= c for s, ok in rows) / len(rows) for c in grid}
        best = max(grid, key=lambda c: (score[c], c))
        saved[task] = {"conf": best, "iou": IOU}
        print(f"{task}: conf={best} val accuracy={score[best]:.4f}")
    THRESHOLDS.write_text(json.dumps(saved, indent=2))


if __name__ == "__main__":
    main()
