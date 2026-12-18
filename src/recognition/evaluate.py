"""Evaluate one frozen recognizer on validation, explicit final test or own images."""

import argparse
import csv
import hashlib
import json
import os
import platform
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

import cv2 as cv
import numpy as np

from recognition.classical import cards, rps
from recognition.common import Recognizer
from recognition.dataset import LABELS, additional_samples, official_samples, read_image
from recognition.metrics import classification, detection_metrics


@dataclass
class Model:
    """One loaded recognizer and the settings needed to reproduce its run."""

    recognizer: Recognizer
    artifact: Path
    settings: dict
    device: str = "cpu"
    synchronize: Callable[[], None] | None = None
    # A view of the same weights with standard detection validation settings.
    detector: Recognizer | None = None


def load_model(task, method):
    if method == "yolo":
        raise RuntimeError(f"{task} YOLO loader is not connected.")
    if task == "rps":
        return Model(
            rps.RPSRecognizer(rps.MODEL),
            rps.MODEL,
            {"pooling": "equal_scales", "spatial": "bilinear"},
        )
    return Model(cards.CardRecognizer(cards.MODEL), cards.MODEL, {"mask": "tolerant"})


def evaluate(task, method, split, output, additional=None):
    if output.exists():
        raise FileExistsError(f"{output} already exists. Choose a fresh --output")

    model = load_model(task, method)
    if model.device != "cpu" and model.synchronize is None:
        raise ValueError("Provide a device synchronization callback for timing")

    if split == "additional":
        directory = additional
        rows = additional_samples(task, directory)
    else:
        directory, rows = official_samples(task, split)

    labels = LABELS[task]
    summary = run_metadata(model, directory)
    summary.update(task=task, method=method, split=split, labels=labels)

    measure_ap = method == "yolo" and split != "additional"
    if measure_ap:
        if model.detector is None:
            raise ValueError("Missing standard YOLO validation predictor")
        summary["versions"]["pycocotools"] = version("pycocotools")

    predictions, records = predict_split(model, method, labels, directory, rows)
    _, scores = summarize(predictions, labels)
    summary.update(scores)

    if measure_ap:
        collect_detections(
            model.detector, directory, rows, predictions, records, labels
        )
        summary.update(detection_metrics(records, labels))

    save_run(output, predictions, records, summary)
    print(
        f"{output}  {scores['correct']}/{len(rows)}  macro F1 {scores['macro_f1']:.4f}"
        f"  mean {scores['mean_ms']:.2f} ms"
    )


def predict_split(model, method, labels, directory, rows):
    """Time one classification per image, including misses in the saved rows."""
    predictions = []
    records = {}

    for index, row in enumerate(rows):
        name = row["filename"]
        image = read_image(directory / name)
        digest = hashlib.sha256(image).hexdigest()
        if index == 0:
            model.recognizer.predict(image)  # Untimed warm-up.

        result, elapsed_ms = timed_prediction(model, image)
        if method == "yolo":
            boxes = detections(result, labels)
            records[name] = {"inference": boxes}
            label = boxes[0]["label"] if boxes else None
        else:
            label = result.label
            if len(result.predictions) > 1 or (
                label is not None and label not in labels
            ):
                raise ValueError(f"Invalid classical prediction for {name}")

        truth = row["class_name"]
        if label is None:
            outcome = "missing"
        elif label == truth:
            outcome = "correct"
        else:
            outcome = "wrong"

        prediction = {
            "filename": name,
            "truth": truth,
            "prediction": label or "",
            "outcome": outcome,
            "ms": elapsed_ms,
            "image_sha256": digest,
        }
        predictions.append(prediction)

    return predictions, records


def timed_prediction(model, image):
    """Wait for queued device work on both sides of the measured call."""
    if model.synchronize:
        model.synchronize()
    start = perf_counter_ns()
    result = model.recognizer.predict(image)
    if model.synchronize:
        model.synchronize()
    elapsed_ms = (perf_counter_ns() - start) / 1_000_000
    return result, elapsed_ms


def collect_detections(detector, directory, rows, predictions, records, labels):
    """Add every standard detection to the corresponding untimed AP record."""
    for row, saved in zip(rows, predictions, strict=True):
        name = row["filename"]
        image = read_image(directory / name)
        if hashlib.sha256(image).hexdigest() != saved["image_sha256"]:
            raise ValueError(f"Image changed between passes: {name}")

        result = detector.predict(image)
        record = records[name]
        record["truth"] = row["class_name"]
        record["truth_xywh"] = truth_box(row, image)
        record["evaluation"] = detections(result, labels)


def detections(result, labels):
    """Validate YOLO output and put the highest-confidence box first."""
    boxes = []
    for prediction in result.predictions:
        confidence = prediction.confidence
        if (
            prediction.label not in labels
            or confidence is None
            or not 0 <= confidence <= 1
        ):
            raise ValueError(f"Invalid YOLO prediction {prediction}")

        box = prediction.bbox
        if box is None or not np.isfinite(box).all():
            raise ValueError(f"Invalid YOLO box {box}")
        x1, y1, x2, y2 = box
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Empty YOLO box {box}")

        boxes.append(
            {
                "label": prediction.label,
                "confidence": float(confidence),
                "bbox": [float(value) for value in box],
            }
        )

    return sorted(boxes, key=lambda box: box["confidence"], reverse=True)


def truth_box(row, image):
    """Convert normalized center coordinates to COCO pixel coordinates."""
    height, width = image.shape[:2]
    if int(row["image_width"]) != width or int(row["image_height"]) != height:
        raise ValueError(f"Annotation size mismatch for {row['filename']}")

    box_width = width * float(row["width_norm"])
    box_height = height * float(row["height_norm"])
    left = width * float(row["x_center"]) - box_width / 2
    top = height * float(row["y_center"]) - box_height / 2
    return [left, top, box_width, box_height]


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


def run_metadata(model, directory):
    return {
        "directory": Path(os.path.relpath(directory)).as_posix(),
        "artifact": Path(os.path.relpath(model.artifact)).as_posix(),
        "artifact_sha256": hashlib.sha256(model.artifact.read_bytes()).hexdigest(),
        "settings": model.settings,
        "device": model.device,
        "hardware": {
            "cpu": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "os": platform.platform(),
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "opencv": cv.__version__,
        },
        "timing": {
            "scope": "perf_counter_ns around predict(BGR), batch 1, one first-image warmup",
            "synchronized": bool(model.synchronize),
            "opencv_threads": cv.getNumThreads(),
            "openblas_threads": os.getenv("OPENBLAS_NUM_THREADS"),
        },
    }


def save_run(output, predictions, records, summary):
    output.mkdir(parents=True)
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=predictions[0].keys())
        writer.writeheader()
        writer.writerows(predictions)

    if records:
        save_json(output / "detections.json", records)
    save_json(output / "summary.json", summary)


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
    args = parser.parse_args(argv)
    split = "additional" if args.additional else args.split
    output = (
        args.output or Path("development/evidence") / split / args.task / args.method
    )
    cv.setNumThreads(1)
    try:
        evaluate(args.task, args.method, split, output, args.additional)
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
