"""Render official classification matrices, training curves and optional matched examples."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from recognition import PROJECT_ROOT
from recognition.dataset import LABELS, ROOTS, read_image
from recognition.evaluate import load_model, summarize


def read_run(path):
    summary = json.loads((path / "classification.json").read_text(encoding="utf-8"))
    with (path / "predictions.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    matrix, metrics = summarize(rows, summary["labels"])
    by_name = {row["filename"]: row for row in rows}
    if len(by_name) != len(rows):
        raise ValueError(f"Duplicate filenames in {path}")
    for key, value in metrics.items():
        if summary[key] != value:
            raise ValueError(f"Inconsistent {key} in {path}")
    return summary, by_name, matrix


def check_pair(first, second):
    first_summary, left, _ = first
    second_summary, right, _ = second
    for key in ("task", "split", "labels", "hardware", "device", "timing"):
        if first_summary[key] != second_summary[key]:
            raise ValueError(f"Cannot compare different {key}")
    if first_summary["method"] == second_summary["method"]:
        raise ValueError("Choose one classical and one YOLO run")

    if left.keys() != right.keys():
        raise ValueError("Image membership differs")
    for name, row in left.items():
        if row["truth"] != right[name]["truth"]:
            raise ValueError(f"Different ground truth for {name}")


def confusion(summary, matrix):
    """Rows are ground truth. The last column contains recognition failures."""
    labels = summary["labels"]
    large = len(labels) > 3
    fig = Figure(figsize=(10, 10.3) if large else (5, 3.8), layout="constrained")
    ax = fig.subplots()
    limit = int(matrix.sum(axis=1).max())
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=limit, interpolation="nearest")
    ax.set_xticks(range(len(labels) + 1), labels + ["Missing"], rotation=90 if large else 0)
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(length=0, labelsize=10 if large else 11, pad=4)
    ax.set(xlabel="Predicted class", ylabel="True class")
    task = "Playing cards" if large else "RPS"
    method = "YOLO" if summary["method"] == "yolo" else "Classical"
    ax.set_title(f"{task}  /  {method}     |     {summary['images']} test images", pad=12)
    if large:
        for i in range(4, len(labels), 4):
            ax.axhline(i - 0.5, color="#c9d5df", lw=0.6)
            ax.axvline(i - 0.5, color="#c9d5df", lw=0.6)
    ax.axvline(len(labels) - 0.5, color="#63788b", lw=1)
    for (y, x), count in np.ndenumerate(matrix):
        if count or not large:
            ax.text(x, y, str(count), ha="center", va="center",
                    fontsize=9 if large else 14,
                    color="white" if count > limit * 0.55 else "#153148")
    return fig


def training_curves():
    """Plot the validation metrics logged during each training run."""
    fig = Figure(figsize=(8, 3.4), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    for ax, task in zip(axes, ("rps", "cards")):
        path = PROJECT_ROOT / "models" / task / "results.csv"
        with path.open(newline="") as file:
            rows = list(csv.DictReader(file))
        epochs = [int(row["epoch"]) for row in rows]
        for key, color in [("mAP50", "#006c76"), ("mAP50-95", "#ad4516")]:
            values = [float(row[f"metrics/{key}(B)"]) for row in rows]
            ax.plot(epochs, values, color=color, label=key, lw=2)
        ax.set(title="RPS" if task == "rps" else "Playing cards",
               xlabel="Epoch", ylim=(0, 1.03))
        ax.set_xticks([1, 10, 20, 30, 40, 50, 60] if task == "rps" else [1, 2, 4, 6, 8, 10])
        ax.grid(axis="y", color="#dae2e8")
        ax.legend(loc="lower right", frameon=False)
    axes[0].set_ylabel("Validation mAP")
    return fig


# Curated after scoring. These identifiers are used only for presentation.
SAMPLES = {
    "rps": ["test_00047.jpg", "test_00003.jpg", "test_00041.jpg",
            "test_00012.jpg", "test_00062.jpg", "test_00059.jpg"],
    "cards": ["test_00309.png", "test_00301.png", "test_00065.png"],
}


def example(name, image, classical, yolo, recognizer, task):
    result = recognizer.predict(image, include_intermediates=True)
    if (result.label or "") != classical["prediction"]:
        raise ValueError(f"Classical prediction changed for {name}")
    boxes = json.loads(yolo["detections"])
    if (boxes[0]["label"] if boxes else "") != yolo["prediction"]:
        raise ValueError(f"YOLO prediction mismatch for {name}")

    views = [("Input", image)]
    stages = {"hog": "HOG"} if task == "rps" else {"outline": "Outline", "rectified": "Rectified"}
    for key, title in stages.items():
        if key in result.intermediates:
            views.append((title, result.intermediates[key]))
    views.append(("YOLO detections" if boxes else "No detection", image))
    widths = [im.shape[1] / im.shape[0] for _, im in views]
    fig = Figure(figsize=(10, 10 / sum(widths) + 0.85), layout="constrained")
    axes = fig.subplots(1, len(views), width_ratios=widths)
    fig.suptitle(
        f"{name}     |     Truth: {classical['truth']}     |     "
        f"Classical: {classical['prediction'] or 'missing'}     |     "
        f"YOLO: {yolo['prediction'] or 'missing'}", fontsize=13, weight="bold",
    )
    for ax, (title, view) in zip(axes, views):
        rgb = view[..., ::-1] if view.ndim == 3 else view
        ax.imshow(rgb, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=12)
        ax.set_axis_off()

    # Stack labels in confidence order so nearly coincident boxes stay readable.
    for index, box in enumerate(boxes):
        color = "#ffbd36" if index == 0 else "#62eeff"
        x1, y1, x2, y2 = box["bbox"]
        ax = axes[-1]
        ax.add_patch(Rectangle((x1, y1), x2-x1, y2-y1, fill=False, ec=color, lw=2))
        ax.text(0.02, 0.97-index*0.13, f"{box['label']} {box['confidence']:.3f}",
                transform=ax.transAxes, va="top", color=color, weight="bold",
                bbox={"facecolor": "#102135", "edgecolor": "none", "pad": 2})
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", action="store_true", help="also render selected official images")
    args = parser.parse_args()
    mpl.rcParams.update({"svg.hashsalt": "IF4073", "text.color": "#153148"})
    root = PROJECT_ROOT / "results"
    for task, names in SAMPLES.items():
        folder = root / task
        classical = read_run(folder / "classical")
        yolo = read_run(folder / "yolo")
        check_pair(classical, yolo)
        for method, (summary, _, matrix) in zip(("classical", "yolo"), (classical, yolo)):
            if summary["method"] != method or tuple(summary["labels"]) != LABELS[task]:
                raise ValueError(f"Unexpected method or labels in {folder / method}")
            if summary["task"] != task or summary["split"] != "test":
                raise ValueError(f"Expected official {task} results")
            path = folder / method / "confusion.svg"
            confusion(summary, matrix).savefig(path, metadata={"Date": None})
            print(path)

        if args.samples:
            output = folder / "samples"
            output.mkdir(exist_ok=True)
            recognizer = load_model(task, "classical")
            for name in names:
                image = read_image(ROOTS[task] / "test" / "images" / name)
                fig = example(name, image, classical[1][name], yolo[1][name], recognizer, task)
                fig.savefig(output / (Path(name).stem + ".png"), dpi=150)
                print(task, name, classical[1][name]["prediction"], yolo[1][name]["prediction"])

    training_curves().savefig(root / "training.svg", metadata={"Date": None})


if __name__ == "__main__":
    main()
