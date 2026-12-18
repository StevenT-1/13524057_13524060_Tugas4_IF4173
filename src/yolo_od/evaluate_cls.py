import csv
import json

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from .dataset import DATASETS, ROOT, class_names, images, true_class
from .inference import predict, thresholds

NONE = -1  # no detection, always counted as wrong


def main():
    for task in DATASETS:
        names = class_names(task)
        labels = list(range(len(names)))
        out = ROOT / "results" / task
        out.mkdir(parents=True, exist_ok=True)
        rows, truth, guess = [], [], []
        for path in images(task, "test"):
            found = predict(task, cv2.imread(str(path)))["detections"]
            actual = true_class(path)
            predicted = found[0]["class_id"] if found else NONE
            truth.append(actual)
            guess.append(predicted)
            rows.append([path.name, names[actual],
                         names[predicted] if found else "none",
                         found[0]["confidence"] if found else 0])
        with open(out / "predictions.csv", "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["image", "actual", "predicted", "confidence"])
            writer.writerows(rows)
        metrics = {
            "accuracy": accuracy_score(truth, guess),
            "macro_f1": f1_score(truth, guess, labels=labels, average="macro", zero_division=0),
            "no_detection": guess.count(NONE),
            "images": len(truth),
            "thresholds": thresholds(task),
        }
        (out / "classification.json").write_text(json.dumps(metrics, indent=2))
        print(task, metrics)

        matrix = confusion_matrix(truth, guess, labels=labels + [NONE])[:len(names)]
        size = max(5, len(names) * 0.28)
        plt.figure(figsize=(size + 1, size))
        plt.imshow(matrix, cmap="Blues")
        plt.colorbar()
        plt.xticks(range(len(names) + 1), names + ["none"], rotation=90)
        plt.yticks(range(len(names)), names)
        for y, x in zip(*matrix.nonzero()):
            plt.text(x, y, matrix[y, x], ha="center", va="center", fontsize=7,
                     color="white" if matrix[y, x] > matrix.max() / 2 else "black")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.title(f"YOLO confusion matrix ({task})")
        plt.tight_layout()
        plt.savefig(out / "confusion_matrix.png", dpi=150)
        plt.close()


if __name__ == "__main__":
    main()
