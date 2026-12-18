# IF4073 Assignment 4: Gesture and playing-card recognition

This Python desktop application recognizes a rock-paper-scissors gesture or
one of 52 playing cards in a single image. The same interface lets you compare
classical image processing with fine-tuned YOLO11n models.

**Contributors**
Benedict Darrel Setiawan (13524057) and Steven Tan (13524060)

## Install and run

Use [uv](https://docs.astral.sh/uv/) and Python 3.12 with Tkinter on a desktop
with a graphical display. Run these commands from the repository root.
All four fitted models are included. You can use your own images without
downloading the official dataset or training a model.

The lockfile pins Ultralytics 8.4.244, PyTorch 2.15.0, OpenCV 5.1.0.95,
NumPy 2.5.5, Pillow 13.0.0, PyYAML 6.0.5 and Matplotlib 3.11.2.

```sh
uv sync --locked
uv run --locked python -m gui.app
```

1. Click **Open image** and choose a clear hand gesture or a fully visible, face-up card.
2. Select **Rock-paper-scissors** or **Playing cards**, then **Classical** or **YOLO**.
3. Click **Recognize** to see the prediction, processing time and image views.
   Switch methods and click **Recognize** again to compare the same image.

The GUI shows **No recognition** when the method returns no prediction.

## Recognition methods

| Task | Classical | YOLO |
|---|---|---|
| Gestures | Combines multiscale HOG features using VLAD and classifies them with ridge regression. Shows grayscale and HOG views. | Detects the hand and labels it paper, rock or scissors. |
| Playing cards | Finds and rectifies the card, then matches its HOG features to the nearest class prototype. Shows the mask, outline and rectified card. | Detects the whole card and predicts a single rank and suit label, such as `8H`. |

YOLO draws the detected boxes, labels and confidence scores. The highest
confidence determines the image prediction. The [selected thresholds](configs/thresholds.json)
use confidence 0.60 for gestures and 0.05 for cards, with IoU 0.70 for both.

## Official test results

Each method processed all 69 gesture images and all 520 card images.
Missing predictions count as errors. Macro F1 includes all target classes.
The method links open the classification confusion matrices.

| Task | Method | Correct | Missing | Accuracy | Macro F1 | Mean ms/image | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Gestures | [Classical](results/rps/classical/confusion.svg) | 50/69 | 0 | 72.46% | 0.7231 | 13.78 | N/A | N/A |
| Gestures | [YOLO](results/rps/yolo/confusion.svg) | 64/69 | 3 | 92.75% | 0.9481 | 64.32 | 0.9092 | 0.6021 |
| Cards | [Classical](results/cards/classical/confusion.svg) | 520/520 | 0 | 100.00% | 1.0000 | 3.84 | N/A | N/A |
| Cards | [YOLO](results/cards/yolo/confusion.svg) | 508/520 | 0 | 97.69% | 0.9725 | 98.04 | 0.9905 | 0.9199 |

Times cover one complete CPU prediction per image after warm-up on an AMD
Ryzen 7 7840HS. They exclude loading, drawing and scoring. Ultralytics
evaluates detection AP separately using all standard postprocessed detections.

To rebuild the matrices and [validation curves](results/training.svg) from
the saved results and training logs alone, run the following command.

```sh
uv run --locked python -m recognition.figures
```

## Reproduce experiments with the official dataset

Extract the course-provided `IF4073-Tugas4-Dataset.zip` at the repository root.
Keep the original splits and annotations. Each task directory should contain
`data.yaml`, `train/`, `valid/` and `test/`.

```text
IF4073-Tugas4-Dataset/
  rock-paper-scissors/
  playing-cards/
```

### Matched examples

Use the official images, saved YOLO detections and fitted classical models to
generate selected comparisons in `results/<task>/samples/`. Only the selected
classical stages are recomputed.

```sh
uv run --locked python -m recognition.figures --samples
```

### Evaluation

Use the shipped models for the published comparison. Validation is the default.
For example, run `uv run --locked python -m recognition.evaluate rps classical --output runs/check-rps`
with a fresh output directory.

The following PowerShell commands run the official test evaluation sequentially.
**The `--replace` flag overwrites the saved numerical results.** Use a separate
copy to preserve the published measurements.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
foreach ($task in 'rps', 'cards') {
    foreach ($method in 'classical', 'yolo') {
        uv run --locked python -m recognition.evaluate $task $method --split test --replace
        if ($LASTEXITCODE) { throw "Evaluation failed for $task $method" }
    }
}
```

Each run writes `classification.json` and `predictions.csv` under
`results/<task>/<method>/`. YOLO also writes `detection.json`.
Rerun the figure commands to update the plots.

### Training

Classical training requires new output files. These commands keep the shipped
models intact.

```sh
uv run --locked python -m recognition.classical.train rps runs/rps/classical.npz
uv run --locked python -m recognition.classical.train cards runs/cards/classical.npz
```

Run YOLO training in a separate copy. It starts from COCO-pretrained
`yolo11n.pt`, which may require a download, and replaces the fitted weights
and training logs. The last command selects thresholds on validation data
and replaces `configs/thresholds.json`.

```sh
uv run --locked python -m recognition.yolo.train rps
uv run --locked python -m recognition.yolo.train cards
uv run --locked python -m recognition.yolo.select_thresholds
```

The gesture run recorded 60 epochs. The card configuration allows 80 epochs,
but the supplied card log contains 10. Use the included checkpoints to
reproduce inference with the exact submitted weights.

## Project layout

| Path | Contents |
|---|---|
| [src/gui/](src/gui/) | Tkinter application |
| [src/recognition/](src/recognition/) | Classical and YOLO methods, training, evaluation and figures |
| [models/](models/) | Per-task `classical.npz`, `best.pt` and YOLO training records |
| [configs/](configs/) | YOLO training settings and inference thresholds |
| [results/](results/) | Official metrics, predictions, matrices and training curves |
| [pyproject.toml](pyproject.toml) and [uv.lock](uv.lock) | Python requirements and locked dependency versions |
