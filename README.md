# IF4073 Assignment 4 · Gesture and playing-card recognition

This Python project recognizes rock-paper-scissors gestures (3 classes) and
whole playing cards (52 classes) with two methods: classical image processing
and a fine-tuned YOLO11n. One Tkinter GUI runs both methods on a single image
and shows the result, the intermediate views and the processing time.

Status: classical recognition, YOLO models, GUI and YOLO evaluation are done.
Connecting YOLO to `recognition.evaluate` and the real-time bonus are pending
(see [Pending work](#pending-work)).

## Requirements

- Python 3.12 or newer, with Tk (the Python that `uv` installs includes it).
  On Debian or Ubuntu with a system Python, install `python3-tk`.
- [uv](https://docs.astral.sh/uv/) for the environment. `pyproject.toml` and
  `uv.lock` pin everything.

| Library | Locked version | Used for |
|---|---|---|
| ultralytics (with torch 2.15.0) | 8.4.244 | YOLO training and inference |
| opencv-python | 5.1.0.95 | Image processing, classical method |
| numpy | 2.5.5 | Arrays, features |
| scikit-learn | 1.10.0 | Metrics |
| pillow | 13.0.0 | GUI images |
| pyyaml | 6.0.5 | Dataset and training configuration |
| matplotlib | 3.11.2 | Confusion matrices |
| pycocotools (group `evaluation`) | 2.0.11 | AP for the shared evaluator |

Models: YOLO11n pretrained on COCO (`yolo11n.pt`), fine-tuned once per
problem. Fitted classical models are in `artifacts/classical/`, fine-tuned
YOLO weights in `models/`. The GUI runs without training and without the
dataset.

## Setup

```powershell
uv sync --locked
```

## Run the GUI

```powershell
uv run --locked python -m gui.app
```

1. Choose **Open image**.
2. Choose the problem (Rock-paper-scissors or Playing cards) and the method
   (Classical or YOLO).
3. Choose **Recognize**.

The window shows the input, then the result for the chosen method:

- **Classical:** grayscale and HOG views for gestures; paper mask, card
  outline and rectified card for cards. The label is shown, or "No
  recognition" when it fails.
- **YOLO:** the image with every bounding box, class and confidence. The line
  above the images shows the top detection and how many other boxes exist.

The time is one plain prediction (preprocessing and inference), without model
loading and after one untimed warm-up. The views come from a second,
untimed call.

## Project layout

| Path | Content |
|---|---|
| `src/gui/` | Tkinter GUI (`app.py`) |
| `src/recognition/` | Shared contract, dataset checks, metrics, classical methods, shared evaluator |
| `src/yolo_od/` | YOLO training, thresholds, inference, evaluation, error samples |
| `artifacts/classical/` | Fitted `rps.npz` and `cards.npz` |
| `models/<task>/` | Fine-tuned `best.pt`, `args.yaml`, `results.csv` |
| `configs/` | YOLO training configs and validation-selected `thresholds.json` |
| `results/<task>/` | YOLO test metrics, confusion matrix and example images |
| `IF4073-Tugas4-Dataset/` | Official dataset, local only (not committed) |

## Classical recognition

From the repository root. Replace the example filenames with your own images.
No training or official dataset is needed for inference.

```powershell
uv run --locked python -m recognition.classical rps hand.jpg
uv run --locked python -m recognition.classical cards card.png --output development/card
```

The command prints the label or `None` on recognition failure. Optional
`--output` saves the input and available intermediate views in a new folder.

| Recognizer | Fitted file in `artifacts/` | Prediction |
|---|---|---|
| [RPSRecognizer](src/recognition/classical/rps.py) | `classical/rps.npz` | Bilinear HOG at three scales, equal-scale VLAD and ridge scores |
| [CardRecognizer](src/recognition/classical/cards.py) | `classical/cards.npz` | Tolerant paper mask, hull and perspective correction, then nearest whole-card HOG mean |

[Training](src/recognition/classical/train.py) uses only the official training
split. See `uv run --locked python -m recognition.classical.train --help` for
the reproduction command. It requires a fresh `.npz` destination.

## YOLO recognition

Both models start from COCO-pretrained `yolo11n.pt`, a small and fast variant,
and are fine-tuned on the official training split only. The validation split
selects thresholds, and the test split is used for the final evaluation.
`runs/<task>_data.yaml` is generated from the official `data.yaml`, which stays
unmodified.

| Setting | Gestures | Cards |
|---|---|---|
| Config | `configs/rps.yaml` | `configs/cards.yaml` |
| Configured epochs, patience | 60, 15 | 80, 15 |
| Epochs actually run | 60 | 10 (stopped early) |
| Image size, batch, seed | 640, 16, 0 | 640, 16, 0 |
| Horizontal flip | 0.5 | 0.0 (mirrored ranks and suits do not exist) |
| Confidence threshold | 0.6 | 0.05 |
| IoU threshold | 0.7 | 0.7 |

The confidence threshold is chosen on the validation split: the best accuracy
of the highest-confidence detection per image, taking the highest threshold
among ties. The highest-confidence box always survives non-maximum
suppression, so IoU does not change that prediction and stays at 0.7.

Reproduce, with the official dataset in place (see below):

```powershell
uv run --locked python -m yolo_od.dataset                 # check the split sizes
uv run --locked python -m yolo_od.train rps               # add --device 0 for a GPU
uv run --locked python -m yolo_od.train cards
uv run --locked python -m yolo_od.select_thresholds       # validation only
uv run --locked python -m yolo_od.evaluate_cls            # accuracy, macro F1, confusion matrix
uv run --locked python -m yolo_od.evaluate_det            # mAP and timing
uv run --locked python -m yolo_od.error_samples           # correct, wrong and missed examples
```

Each classification keeps one prediction per image (the highest confidence)
and counts a missing detection as wrong. mAP uses Ultralytics' standard test
evaluation with all detections. Outputs go to `results/<task>/`.

### YOLO results on the test split

Measured on Windows with an Intel CPU. Time is the mean over the test split.

| Problem | Images | Accuracy | Macro F1 | mAP50 | mAP50-95 | No detection | Mean time |
|---|---|---|---|---|---|---|---|
| Gestures | 69 | 0.9275 | 0.9481 | 0.9092 | 0.6021 | 3 | 28.6 ms |
| Cards | 520 | 0.9769 | 0.9725 | 0.9905 | 0.9199 | 0 | 36.5 ms |

## Reproduce validation and evaluation (shared evaluator)

Place the unmodified official folders `rock-paper-scissors/` and
`playing-cards/` under `IF4073-Tugas4-Dataset/` at the repository root.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
uv run --locked python -m recognition.evaluate rps classical --output development/validation/rps
uv run --locked python -m recognition.evaluate cards classical --output development/validation/cards
```

[Evaluation](src/recognition/evaluate.py) defaults to validation and saves
per-image predictions and a summary under
`development/evidence/<split>/<task>/<method>/`. Choose a fresh directory
with `--output` for repeat runs. Only use `--split test` for final paired
evaluation. For independent testing, keep the original images and clips in
`additional/` for submission. Use `--additional additional/rps` or
`--additional additional/cards` with one subfolder per exact class name.

## Final comparison

After freezing both methods, run on the same device with the same thread
settings and keep the saved CSV and JSON files for the report.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
foreach ($task in 'rps','cards') {
    uv run --locked --group evaluation python -m recognition.evaluate $task classical --split test
}
```

YOLO results currently come from the `yolo_od` commands above. The YOLO branch
of `recognition.evaluate` raises "not connected" until it is wired up.

## Pending work

- Connect YOLO in [load_model](src/recognition/evaluate.py). Use
  `yolo_od.recognizer.YoloRecognizer`, and a second instance with
  `conf=0.001` for `Model.detector` (standard validation settings for AP).
- Real-time webcam recognition (bonus).
