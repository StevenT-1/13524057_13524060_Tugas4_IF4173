# IF4073 Assignment 4 · Gesture and playing-card recognition

This Python project compares classical recognition and YOLO for rock, paper,
scissors and 52 whole playing cards. Classical inference and evaluation work
now. The shared GUI and both YOLO models are still pending.

## Run a classical prediction

From the repository root, use Python 3.12 and uv. The lockfile supplies
NumPy 2.5.5 and opencv-python 5.1.0.95. Replace the example filenames with
your own images. No training or official dataset is needed for inference.

```powershell
uv sync --locked
uv run --locked python -m recognition.classical rps hand.jpg
uv run --locked python -m recognition.classical cards card.png --output development/card
```

The command prints the label or `None` on recognition failure. Optional
`--output` saves the input and available intermediate views in a new folder.

| Recognizer | Fitted file in `artifacts/` | Prediction |
|---|---|---|
| [RPSRecognizer](src/recognition/classical/rps.py) | `classical/rps.npz` | Bilinear HOG at three scales, equal-scale VLAD and ridge scores |
| [CardRecognizer](src/recognition/classical/cards.py) | `classical/cards.npz` | Tolerant paper mask, hull and perspective correction, then nearest whole-card HOG mean |

## Integrate with the GUI and YOLO

```python
from recognition.classical.cards import CardRecognizer
from recognition.classical.rps import RPSRecognizer

models = {"rps": RPSRecognizer(), "cards": CardRecognizer()}  # once at startup
result = models[task].predict(image, include_intermediates=True)
```

Use one GUI with image, task and method selection. Show the input, classical
intermediates, label or failure, and elapsed prediction time. Pass only BGR
uint8 pixels to [predict](src/recognition/common.py). Return an empty prediction
list for a miss and propagate errors. YOLO should return all postprocessed
boxes in original pixel coordinates (xyxy), sorted by descending confidence,
using exact dataset labels. The first detection supplies `result.label`.

Connect both YOLO loaders in [load_model](src/recognition/evaluate.py).
Provide the checkpoint, settings, device and
accelerator synchronization when needed. Reuse the weights for a separate
`Model.detector` with standard validation settings for AP50 and AP50–95.

## Reproduce validation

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
evaluation after integration. For independent testing, keep the original
images and clips in `additional/` for submission. Use `--additional additional/rps`
or `--additional additional/cards` with one subfolder per exact class name.

[Training](src/recognition/classical/train.py) uses only the official training
split. See `uv run --locked python -m recognition.classical.train --help` for
the separate reproduction command. It requires a fresh .npz destination.

## Final comparison (pending YOLO)

First verify YOLO on validation. After freezing both methods, run on the
same device with the same thread settings. Keep the saved CSV and JSON files
for the report.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
foreach ($task in 'rps','cards') {
    foreach ($method in 'classical','yolo') {
        uv run --locked --group evaluation python -m recognition.evaluate $task $method --split test
    }
}
```

## Real-time YOLO recognition

For each loaded YOLO model, [run_source](src/recognition/realtime.py)
accepts camera index 0 or a video Path. Supply a new output Path to log
frames and press S to save snapshots. A GUI with its own capture loop can
use `annotate(frame, model.predict(frame))`.
