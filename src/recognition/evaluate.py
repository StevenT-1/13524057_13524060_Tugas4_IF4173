"""Classify one split on CPU and evaluate YOLO boxes separately."""

import argparse
import csv
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

import cv2 as cv
import numpy as np
import torch
from ultralytics.utils.torch_utils import get_cpu_info

from recognition import PROJECT_ROOT, results_dir
from recognition.classical import cards, rps
from recognition.dataset import LABELS, additional_samples, official_samples, read_image
from recognition.metrics import classification
from recognition.yolo.evaluate_det import evaluate_detection
from recognition.yolo.recognizer import YoloRecognizer


def load_model(task, method):
    if method == "yolo":
        return YoloRecognizer(task, LABELS[task], device="cpu")
    if task == "rps":
        return rps.RPSRecognizer(rps.MODEL)
    return cards.CardRecognizer(cards.MODEL)


def predict_split(model, directory, rows):
    """One warm-up, then one complete prediction per decoded image."""
    predictions = []
    for index, row in enumerate(rows):
        name = row["filename"]
        image = read_image(directory / name)
        if index == 0:
            model.predict(image)
            # Ultralytics selects its CPU thread count during predictor setup.
            torch.set_num_threads(1)
            cv.setNumThreads(1)

        start = perf_counter_ns()
        result = model.predict(image)
        elapsed_ms = (perf_counter_ns() - start) / 1_000_000

        # The shared contract orders detections by descending confidence.
        truth = row["class_name"]
        label = result.label
        if label is None:
            outcome = "missing"
        else:
            outcome = "correct" if label == truth else "wrong"
        boxes = [
            {"label": p.label, "confidence": p.confidence, "bbox": p.bbox}
            for p in result.predictions if p.bbox is not None
        ]
        predictions.append({
            "filename": name, "truth": truth, "prediction": label or "",
            "outcome": outcome, "ms": elapsed_ms,
            "detections": json.dumps(boxes, allow_nan=False),
        })
    return predictions


def summarize(predictions, labels):
    pairs = ((row["truth"], row["prediction"] or None) for row in predictions)
    matrix, f1 = classification(pairs, labels)
    correct = int(matrix.trace())
    times = [float(row["ms"]) for row in predictions]
    return matrix, {
        "images": len(times),
        "correct": correct,
        "missing": int(matrix[:, -1].sum()),
        "accuracy": correct / len(times),
        "macro_f1": float(f1.mean()),
        "mean_ms": float(np.mean(times)),
        "median_ms": float(np.median(times)),
        "f1": dict(zip(labels, f1.tolist())),
    }


def evaluate(task, method, split, output, additional=None, *, replace=False):
    if split != "test" and output.resolve().is_relative_to((PROJECT_ROOT / "results").resolve()):
        raise ValueError("Keep validation and additional results outside results/")
    if replace and (split != "test" or output != results_dir(task, method)):
        raise ValueError("Replacement is limited to canonical test results")
    if output.exists() and not replace:
        raise FileExistsError(f"{output} already exists. Choose a fresh --output")

    if split == "additional":
        directory, rows = additional, additional_samples(task, additional)
    else:
        directory, rows = official_samples(task, split)

    recognizer = load_model(task, method)
    predictions = predict_split(recognizer, directory, rows)
    _, scores = summarize(predictions, LABELS[task])
    summary = {
        "task": task, "method": method, "split": split, "labels": LABELS[task],
        "directory": Path(os.path.relpath(directory)).as_posix(),
        "device": "cpu", "hardware": get_cpu_info(),
        "timing": {
            "scope": "predict(BGR), batch 1, one first-image warm-up",
            "opencv_threads": cv.getNumThreads(),
            "torch_threads": torch.get_num_threads(),
            "openblas_threads": os.getenv("OPENBLAS_NUM_THREADS"),
            "mkl_threads": os.getenv("MKL_NUM_THREADS"),
            "omp_threads": os.getenv("OMP_NUM_THREADS"),
        },
        "versions": {
            "python": platform.python_version(), "opencv": cv.__version__,
            "numpy": np.__version__, "torch": torch.__version__,
            "ultralytics": version("ultralytics"),
        },
        **scores,
    }
    detection = None
    if method == "yolo":
        summary["settings"] = {
            "conf": recognizer.conf,
            "iou": recognizer.iou,
            "max_det": recognizer.max_det,
        }
        if split != "additional":
            detection = evaluate_detection(recognizer.model, task, split)

    # Finish both evaluations before touching an existing official run.
    output.mkdir(parents=True, exist_ok=replace)
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=predictions[0].keys())
        writer.writeheader()
        writer.writerows(predictions)
    save_json(output / "classification.json", summary)
    if detection is not None:
        save_json(output / "detection.json", detection)
    print(
        f"{output}  {scores['correct']}/{len(rows)}  macro F1 {scores['macro_f1']:.4f}"
        f"  mean {scores['mean_ms']:.2f} ms"
    )


def save_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=LABELS)
    parser.add_argument("method", choices=["classical", "yolo"])
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--split", choices=["valid", "test"], default="valid")
    source.add_argument(
        "--additional", type=Path, help="folder with one subfolder per class"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--replace", action="store_true", help="replace canonical test numbers")
    args = parser.parse_args(argv)
    split = "additional" if args.additional else args.split
    output = args.output
    if output is None:
        if split == "test":
            output = results_dir(args.task, args.method)
        else:
            output = Path("development/evidence") / split / args.task / args.method
    cv.setNumThreads(1)
    try:
        evaluate(args.task, args.method, split, output, args.additional, replace=args.replace)
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
