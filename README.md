# IF4073 Assignment 4: Gesture and playing-card recognition

This desktop application recognizes rock-paper-scissors gestures and 52 playing
cards. Compare classical methods with fine-tuned YOLO11n models on static images,
or use YOLO with a webcam or video file.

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

Select **Rock-paper-scissors** or **Playing cards** under **Task** for either mode.

### Static image

1. Click **Open image** and choose a clear hand gesture or a fully visible, face-up card.
2. Select **Classical** or **YOLO**.
3. Click **Recognize** to see the prediction, processing time and image views.
   Switch methods and click **Recognize** again to compare the same image.

The GUI shows **No recognition** when the method returns no prediction.

## Real-time YOLO

Under **Real-time YOLO**, optionally check **Save results**, then choose
**Live camera** for camera 0 or **Open video** to select a file. The method
selector applies only to static images.

In the preview, press **S** to save an extra frame pair when saving is enabled.
Press **Q** or **Esc**, close the preview or let the video finish to return to
the GUI. The status line shows the saved folder.

### Command line

Run from the repository root and replace the placeholders with video paths.

```powershell
uv run --locked python -m recognition.realtime rps --video "<RPS_VIDEO_PATH>" --no-display --save-results
uv run --locked python -m recognition.realtime cards --video "<CARD_VIDEO_PATH>" --no-display --save-results
uv run --locked python -m recognition.realtime rps --camera 0 --save-results
uv run --locked python -m recognition.realtime cards --camera 0 --save-results
```

Remove `--no-display` for playback and manual capture. Use `--frames N` to
limit a run (required for a headless camera).

### Saved results and timing

**Save results** and `--save-results`
create a fresh `runs/realtime/<task>/<camera-or-video>-<timestamp>/` folder.
Alternatively, `--output <new-directory>` enables saving at an explicit path.
Existing folders are refused. With saving disabled, the preview writes no files.

| Artifact | Use |
|---|---|
| `run_config.json` | Source, dimensions, reported FPS, model, effective thresholds, device, sampling and versions |
| `summary.json` | Frame counts, detection coverage, latency, elapsed seconds, processing FPS, completion status and export errors |
| `frames.jsonl` | Zero-based frame index, inference ms and all predictions with confidence and pixel boxes (x1,y1,x2,y2). Source time in ms is null for cameras or missing/non-increasing video timestamps. |
| `000000_original.png`, `000000_annotated.png` | Matching report images without preview timing text. Saving includes empty detections. |

Sampling starts at frame zero and saves about one pair per source second
(every 30 frames if FPS is unavailable). Override with `--every N`.
Check the summary status before use.
`completed` means file end, `stopped` means user exit, `frame_limit` means the
requested limit and `error` indicates an interrupted run.

For prerecorded video only, append `--export-video` to also save a silent
`annotated.mp4`. This saves the other results and requires an available
OpenCV mp4v encoder, even dimensions and known FPS. Output uses the original
size and constant nominal FPS. Variable frame timing and audio are lost.
Check stderr and `export_error` if encoding or reopening fails. Use the logs
and PNG pairs independently. Keep generated runs local.

Webcam and video recognition use a confidence threshold of 0.50 for both tasks.
The [official image settings](configs/thresholds.json) use 0.60 for gestures
and 0.05 for cards. All use IoU 0.70. CLI overrides `--conf` and `--iou`
apply only to the current run.

Inference latency measures the recognizer call including pre/postprocessing.
Mean, median and maximum exclude loading and one warm-up. Processing FPS is
frames divided by elapsed seconds including subsequent reads, drawing,
logging, enabled preview, snapshots and export finalization. Playback runs
as fast as processing allows. Source FPS describes the input. Coverage is
the fraction of frames with at least one box. Neither coverage nor confidence
measures accuracy. Inspect paired frames for misses and wrong labels.

Part F requires live camera demonstrations for both tasks. The results below
cover only the official static-image datasets.

## Recognition methods

| Task | Classical | YOLO |
|---|---|---|
| Gestures | Combines multiscale HOG features using VLAD and classifies them with ridge regression. Shows grayscale and HOG views. | Detects the hand and labels it paper, rock or scissors. |
| Playing cards | Finds and rectifies the card, then matches its HOG features to the nearest class prototype. Shows the mask, outline and rectified card. | Detects the whole card and predicts a single rank and suit label, such as `8H`. |

YOLO draws boxes, labels and confidence scores for all detections. The
highest-confidence detection determines the static-image prediction.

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

Use the shipped models for the published comparison. Validation is the default
and writes to `runs/evaluation/valid/<task>/<method>/` unless you specify `--output`.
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

The training commands read `configs/<task>.yaml`. The files in
`models/<task>/args.yaml` record historical settings. The gesture run recorded
60 epochs. The card configuration allows 80 epochs, but the supplied card
log contains 10. Use the included checkpoints to
reproduce inference with the exact submitted weights.

## Project layout

| Path | Contents |
|---|---|
| [src/gui/](src/gui/) | Tkinter application |
| [src/recognition/](src/recognition/) | Classical and YOLO methods, training, evaluation and figures |
| [models/](models/) | Per-task `classical.npz`, `best.pt` and YOLO training records |
| [configs/](configs/) | YOLO training settings and inference thresholds |
| [results/](results/) | Official metrics, predictions, confusion matrices and training curves |
| [pyproject.toml](pyproject.toml) and [uv.lock](uv.lock) | Python requirements and locked dependency versions |
