import argparse
import json
import math
import platform
import statistics
import sys
from datetime import datetime
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from recognition import PROJECT_ROOT
from recognition.common import RecognitionResult, Recognizer
from recognition.yolo.recognizer import YoloRecognizer

WINDOW = "Recognition (Q/Esc to quit, S to save when enabled)"
# The validation-selected thresholds maximize per-image accuracy, so the cards
# model keeps very weak boxes (0.05). A live view shows only confident boxes.
LIVE_CONF = 0.5


@lru_cache(maxsize=None)
def load_yolo(task: str, conf: float = LIVE_CONF, iou: float | None = None) -> Recognizer:
    """Load the fine-tuned YOLO model for 'rps' or 'cards' once."""
    from recognition.dataset import LABELS

    return YoloRecognizer(task, LABELS[task], conf=conf, iou=iou)


def results_path(task: str, source: int | Path) -> Path:
    kind = "camera" if isinstance(source, int) else "video"
    return PROJECT_ROOT / "runs" / "realtime" / task / f"{kind}-{datetime.now():%Y%m%d-%H%M%S-%f}"


def _model_config(recognizer):
    if not isinstance(recognizer, YoloRecognizer):
        return {}
    # The first prediction resolves the automatic device and inference size.
    predictor = recognizer.model.predictor
    return {
        "task": recognizer.task,
        "checkpoint": f"models/{recognizer.task}/best.pt",
        "conf": recognizer.conf,
        "iou": recognizer.iou,
        "device": str(predictor.device),
        "imgsz": predictor.imgsz,
        "max_det": recognizer.max_det,
    }


def _positive(value):
    if isinstance(value, (float, int)) and math.isfinite(value) and value > 0:
        return value
    return None


def _open_export(path, fps, size):
    if not fps or any(n % 2 for n in size):
        return None, "MP4 needs known FPS and even frame dimensions"
    try:
        writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"mp4v"), fps, size)
    except cv.error as error:
        return None, str(error)
    if not writer.isOpened():
        writer.release()
        return None, "Cannot open mp4v writer"
    return writer, None


def _check_export(path, size, frames):
    video = cv.VideoCapture(str(path))
    try:
        ok, frame = video.read()
        return (
            ok and frame.shape[1::-1] == size
            and video.get(cv.CAP_PROP_FRAME_COUNT) == frames
        )
    finally:
        video.release()


def run_source(
    recognizer: Recognizer,
    source: int | Path,
    *,
    display: bool = True,
    output: Path | None = None,
    every: int | None = None,
    max_frames: int | None = None,
    export_video: bool = False,
) -> None:
    if every is not None and (output is None or every < 1):
        raise ValueError("Sampling needs an output directory and a positive interval")
    if max_frames is not None and max_frames < 1:
        raise ValueError("The frame limit must be positive")

    camera = isinstance(source, int)
    if export_video and (camera or output is None):
        raise ValueError("Video export requires a video file and a results directory")
    if output is not None and output.exists():
        raise FileExistsError(f"{output} already exists. Choose a new output directory")
    if not camera and not source.is_file():
        raise FileNotFoundError(f"Video file not found: {source}")
    log = None
    writer = None
    export_error = None
    status = "error"
    previous_ms = -1
    window_opened = False
    latencies: list[float] = []
    detected = 0
    started = perf_counter()
    capture = cv.VideoCapture(source if camera else str(source))
    try:
        if not capture.isOpened():
            raise OSError(f"Cannot open {'camera' if camera else 'video'} {source}")

        ok, frame = capture.read()
        if not ok:
            raise OSError(f"Cannot read first frame from {source}")

        if display:
            cv.namedWindow(WINDOW, cv.WINDOW_NORMAL)
            window_opened = True

        recognizer.predict(frame)  # Untimed warm-up so frame 0 does not skew timing.
        size = frame.shape[1::-1]
        expected = _positive(capture.get(cv.CAP_PROP_FRAME_COUNT)) if not camera else None
        if output is not None:
            output.mkdir(parents=True)
            source_fps = _positive(capture.get(cv.CAP_PROP_FPS))
            every = every or max(1, round(source_fps or 30))
            config = {
                **_model_config(recognizer),
                "source_type": "camera" if camera else "video",
                "source": str(source),
                "width": size[0],
                "height": size[1],
                "source_fps": source_fps,
                "every": every,
                "max_frames": max_frames,
                "display": display,
                "export_video": export_video,
                "versions": {
                    "python": platform.python_version(),
                    "opencv": cv.__version__,
                    "numpy": np.__version__,
                    "torch": version("torch"),
                    "ultralytics": version("ultralytics"),
                },
            }
            (output / "run_config.json").write_text(
                json.dumps(config, indent=2, allow_nan=False), encoding="utf-8"
            )
            log = (output / "frames.jsonl").open("w", encoding="utf-8")
            if export_video:
                video_path = output / "annotated.mp4"
                writer, export_error = _open_export(video_path, source_fps, size)
        started = perf_counter()
        last = started
        fps = 0.0
        index = 0
        while ok:
            begin = perf_counter()
            result = recognizer.predict(frame)
            latency = (perf_counter() - begin) * 1000
            latencies.append(latency)
            detected += bool(result.predictions)
            annotated = annotate(frame, result)

            if log is not None:
                predictions = [vars(prediction) for prediction in result.predictions]
                timestamp = None
                if not camera:
                    pos = capture.get(cv.CAP_PROP_POS_MSEC)
                    if math.isfinite(pos) and pos >= 0 and pos > previous_ms:
                        timestamp = previous_ms = pos
                record = {
                    "frame": index,
                    "source_ms": timestamp,
                    "ms": round(latency, 2),
                    "predictions": predictions,
                }
                print(json.dumps(record, default=float, allow_nan=False), file=log)

            if writer is not None and not export_error:
                try:
                    writer.write(annotated)
                except cv.error as error:
                    export_error = str(error)

            key = -1
            if display:
                now = perf_counter()
                instant = 1 / max(now - last, 1e-6)
                last = now
                fps = instant if index == 0 else 0.9 * fps + 0.1 * instant
                cv.imshow(WINDOW, _overlay_stats(annotated, latency, fps))
                key = cv.waitKey(1) & 0xFF

            sampled = every is not None and index % every == 0
            if output is not None and (key in (ord("s"), ord("S")) or sampled):
                _save_pair(output, index, frame, annotated)

            if display and (key in (27, ord("q"), ord("Q")) or _window_closed()):
                status = "stopped"
                return

            index += 1
            if max_frames is not None and index >= max_frames:
                status = "frame_limit"
                return
            ok, frame = capture.read()

        if camera:
            raise OSError(f"Camera {source} stopped delivering frames")
        if expected and index < int(expected):
            raise OSError(f"Video ended early after {index} of {int(expected)} reported frames")
        status = "completed"
    finally:
        capture.release()
        try:
            if writer is not None:
                try:
                    writer.release()
                    if not export_error and not _check_export(video_path, size, len(latencies)):
                        export_error = "Export could not be verified"
                except cv.error as error:
                    export_error = str(error)
            if export_error:
                print(f"Warning: annotated video unavailable: {export_error}", file=sys.stderr)
            if log is not None:
                log.close()
                _write_summary(output, source, latencies, detected, perf_counter() - started,
                               status, export_error)
        finally:
            if window_opened and not _window_closed():
                cv.destroyWindow(WINDOW)


def annotate(frame: np.ndarray, result: RecognitionResult) -> np.ndarray:
    """Draw every detection in input coordinates, leaving the original unchanged."""
    image = frame.copy()
    height, width = image.shape[:2]
    font = cv.FONT_HERSHEY_SIMPLEX
    scale = max(0.45, min(width, height) / 1100)
    color = (80, 240, 120)

    for prediction in result.predictions:
        if prediction.bbox is None or prediction.confidence is None:
            raise ValueError("Real-time YOLO predictions need a box and confidence")
        x1, y1, x2, y2 = map(round, prediction.bbox)
        cv.rectangle(image, (x1, y1), (x2, y2), color, 2)

        label = f"{prediction.label} {prediction.confidence:.2f}"
        (text_width, text_height), baseline = cv.getTextSize(label, font, scale, 1)
        x = max(0, min(x1, width - text_width - 6))
        y = max(text_height + 3, min(y1 - baseline - 3, height - baseline - 3))
        top_left = (x, y - text_height - 3)
        bottom_right = (x + text_width + 6, y + baseline + 2)
        cv.rectangle(image, top_left, bottom_right, color, -1)
        cv.putText(image, label, (x + 3, y), font, scale, (0, 0, 0), 1, cv.LINE_AA)
    return image


def _overlay_stats(image: np.ndarray, latency: float, fps: float) -> np.ndarray:
    """Show speed on the preview only, without adding timing text to saved results."""
    shown = image.copy()
    text = f"{fps:.1f} FPS | {latency:.1f} ms"
    scale = max(0.5, min(image.shape[:2]) / 900)
    cv.putText(shown, text, (10, int(28 * scale) + 4), cv.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv.LINE_AA)
    cv.putText(shown, text, (10, int(28 * scale) + 4), cv.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv.LINE_AA)
    return shown


def _write_summary(directory, source, latencies, detected, seconds, status, export_error):
    summary = {
        "source": str(source),
        "frames": len(latencies),
        "frames_with_detection": detected,
        "status": status,
        "export_error": export_error,
        "elapsed_s": seconds,
        "detection_coverage": detected / len(latencies) if latencies else None,
        "mean_ms": statistics.mean(latencies) if latencies else None,
        "median_ms": statistics.median(latencies) if latencies else None,
        "max_ms": max(latencies, default=None),
        "fps": len(latencies) / seconds if seconds > 0 else None,
    }
    path = directory / "summary.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def _save_pair(directory, index, frame, annotated):
    for name, image in (("original", frame), ("annotated", annotated)):
        path = directory / f"{index:06d}_{name}.png"
        if not cv.imwrite(str(path), image):
            raise OSError(f"Could not write {path}")


def _window_closed():
    try:
        return cv.getWindowProperty(WINDOW, cv.WND_PROP_VISIBLE) < 1
    except cv.error:
        return True


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Real-time YOLO recognition.")
    parser.add_argument("task", choices=["rps", "cards"])
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=0, help="camera index")
    source.add_argument("--video", type=Path, help="video file instead of a camera")
    parser.add_argument("--conf", type=float, default=LIVE_CONF, help="confidence threshold")
    parser.add_argument("--iou", type=float, help="IoU threshold (default: validated value)")
    parser.add_argument("--output", type=Path, help="new folder for frames, log and summary")
    parser.add_argument("--save-results", action="store_true", help="create a unique run folder")
    parser.add_argument("--export-video", action="store_true", help="also save silent annotated MP4")
    parser.add_argument("--every", type=int, help="save every N-th frame pair to --output")
    parser.add_argument("--frames", type=int, help="stop after this many frames")
    parser.add_argument("--no-display", action="store_true", help="no preview window")
    args = parser.parse_args(argv)

    if args.no_display and args.video is None and args.frames is None:
        parser.error("--no-display with a camera needs --frames")
    if args.export_video and args.video is None:
        parser.error("--export-video requires --video")
    if not 0 <= args.conf <= 1 or (args.iou is not None and not 0 <= args.iou <= 1):
        parser.error("Confidence and IoU must be between 0 and 1")
    source = args.video if args.video is not None else args.camera
    if args.output is None and (args.save_results or args.export_video):
        args.output = results_path(args.task, source)

    try:
        run_source(
            load_yolo(args.task, args.conf, args.iou),
            source,
            display=not args.no_display,
            output=args.output,
            every=args.every,
            max_frames=args.frames,
            export_video=args.export_video,
        )
        if args.output:
            print(f"Results: {args.output}")
    except (OSError, ValueError, cv.error, RuntimeError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
