# IF4073 Assignment 4 — Gesture and Playing Card Recognition

A desktop application for recognizing rock-paper-scissors gestures and 52
standard playing cards using classical image processing and YOLO11n.

The application supports static image recognition with both methods, as well
as real-time YOLO recognition through a webcam or video file.

## Contributors

| Name | Student ID |
|---|---|
| Benedict Darrel Setiawan | 13524057 |
| Steven Tan | 13524060 |

## Installation

Requirements:

- Python 3.12 with Tkinter
- [uv](https://docs.astral.sh/uv/)

Run from the repository root:

```sh
uv sync --locked
uv run --locked python -m gui.app
```

All trained models are included. The dataset is only required for training
and evaluation.

## Usage

Select **Rock-paper-scissors** or **Playing cards** under **Task**.

### Static Image

1. Click **Open image** and select an image.
2. Choose **Classical** or **YOLO**.
3. Click **Recognize**.

The application displays the prediction, processing time, and intermediate
or annotated images.

### Real-time Recognition

Under **Real-time YOLO**, select **Live camera** or **Open video**.
Enable **Save results** to record the recognition results.

Press `S` to save an additional frame pair when saving is enabled,
or `Q` / `Esc` to exit the preview.

Real-time recognition is also available through the command line:

```sh
uv run --locked python -m recognition.realtime rps --camera 0 --save-results
uv run --locked python -m recognition.realtime cards --video "video.mp4" --save-results
```

Use `rps` or `cards` to select the task.

| Option | Description |
|---|---|
| `--camera N` | Select a camera |
| `--video PATH` | Open a video file |
| `--save-results` | Save recognition results |
| `--export-video` | Export annotated video (video input only) |
| `--no-display` | Run without a preview |
| `--frames N` | Limit the number of processed frames |
| `--every N` | Save a frame pair every N frames |
| `--output PATH` | Specify a new output directory |
| `--conf VALUE` | Set the confidence threshold |
| `--iou VALUE` | Set the IoU threshold |

Saved results are stored in `runs/realtime/` and include:

- `run_config.json` — recognition settings and input information.
- `summary.json` — processing time, FPS, and detection coverage.
- `frames.jsonl` — frame-by-frame predictions.
- Original and annotated image pairs.
- `annotated.mp4` — optional annotated video without audio.

Real-time recognition uses a confidence threshold of 0.50 and an IoU
threshold of 0.70 by default. Detection coverage measures the proportion
of frames containing detections, not recognition accuracy.

## Recognition Methods

| Task | Classical | YOLO |
|---|---|---|
| Rock-paper-scissors | Multiscale HOG, VLAD, and ridge regression | Fine-tuned YOLO11n |
| Playing cards | Card segmentation, perspective correction, HOG, and nearest prototype classification | Fine-tuned YOLO11n |

## Evaluation Results

Results on the official test dataset:

| Task | Method | Accuracy | Macro F1 | Mean Time (ms) | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|---:|---:|
| RPS | [Classical](results/rps/classical/confusion.svg) | 72.46% | 0.7231 | 13.78 | — | — |
| RPS | [YOLO](results/rps/yolo/confusion.svg) | 92.75% | 0.9481 | 64.32 | 0.9092 | 0.6021 |
| Cards | [Classical](results/cards/classical/confusion.svg) | 100.00% | 1.0000 | 3.84 | — | — |
| Cards | [YOLO](results/cards/yolo/confusion.svg) | 97.69% | 0.9725 | 98.04 | 0.9905 | 0.9199 |

Evaluation uses 69 gesture images and 520 card images. Missing predictions
count as incorrect. Processing times were measured on an AMD Ryzen 7 7840HS
CPU after warm-up, excluding image loading and visualization.

Detailed results are available in [`results/`](results/).

## Reproducing Experiments

### Dataset

Extract the official assignment dataset into the repository root:

```text
IF4073-Tugas4-Dataset/
├── rock-paper-scissors/
└── playing-cards/
```

Each task directory must contain `data.yaml` and the original `train/`,
`valid/`, and `test/` splits.

### Evaluation

Run the following PowerShell commands to evaluate all four trained models:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'

$run = "runs/evaluation/test-$(Get-Date -Format yyyyMMdd-HHmmss)"

foreach ($task in 'rps', 'cards') {
    foreach ($method in 'classical', 'yolo') {
        uv run --locked python -m recognition.evaluate $task $method --split test --output "$run/$task/$method"
        if ($LASTEXITCODE) { throw "Evaluation failed for $task $method" }
    }
}
```

Use `--split valid` instead of `--split test` and a different output
directory to evaluate the validation dataset.

### Classical Method Experiments

Reproduce the method comparisons using the training and validation datasets:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'

uv run --locked --with scikit-learn==1.8.0 python -m recognition.classical.compare_rps
uv run --locked python -m recognition.classical.compare_cards
```

The original RPS fold assignments and predictions are available in
[`results/rps/folds.csv`](results/rps/folds.csv).

### Training

Train the classical models:

```sh
uv run --locked python -m recognition.classical.train rps runs/rps/classical.npz
uv run --locked python -m recognition.classical.train cards runs/cards/classical.npz
```

Train the YOLO models and select confidence thresholds:

```sh
uv run --locked python -m recognition.yolo.train rps
uv run --locked python -m recognition.yolo.train cards
uv run --locked python -m recognition.yolo.select_thresholds
```

Training configurations are available in [`configs/`](configs/).
The original YOLO training settings and logs are included in
[`models/`](models/).

YOLO training and threshold selection overwrite the corresponding model
files, logs, and thresholds. Use a separate repository copy to preserve
the supplied artifacts.

The supplied card model was trained for 10 recorded epochs, although
its training configuration specifies a maximum of 80 epochs.

### Figures

Generate confusion matrices and training curves from the saved results:

```sh
uv run --locked python -m recognition.figures
```

Generate matched recognition examples using the official dataset:

```sh
uv run --locked python -m recognition.figures --samples
```

Export intermediate classical processing stages:

```sh
uv run --locked python -m recognition.classical rps IF4073-Tugas4-Dataset/rock-paper-scissors/valid/images/valid_00003.jpg --output runs/rps-example
uv run --locked python -m recognition.classical cards IF4073-Tugas4-Dataset/playing-cards/valid/images/valid_00901.png --output runs/cards-example
```

Figure generation writes to `results/`. Use a separate repository copy
to preserve the original figures.

Experimental results may vary with hardware, numerical libraries,
and random initialization.

## Repository Structure

| Path | Description |
|---|---|
| [`src/gui/`](src/gui/) | Desktop application |
| [`src/recognition/`](src/recognition/) | Recognition, training, and evaluation |
| [`models/`](models/) | Trained models and training logs |
| [`configs/`](configs/) | Training and recognition settings |
| [`results/`](results/) | Evaluation results and figures |
| `pyproject.toml` | Project dependencies |
| `uv.lock` | Locked dependency versions |
