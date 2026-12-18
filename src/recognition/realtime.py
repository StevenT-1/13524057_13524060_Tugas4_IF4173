import argparse
import json
import statistics
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from recognition.common import RecognitionResult, Recognizer

WINDOW = "Recognition (Q/Esc to quit, S to save when enabled)"
# The validation-selected thresholds maximize per-image accuracy, so the cards
# model keeps very weak boxes (0.05). A live view shows only confident boxes.
LIVE_CONF = 0.5


@lru_cache(maxsize=None)
def load_yolo(task: str, conf: float = LIVE_CONF, iou: float | None = None) -> Recognizer:
    """Load the fine-tuned YOLO model for 'rps' or 'cards' once."""
    from recognition.dataset import LABELS
    from recognition.yolo.recognizer import YoloRecognizer

    return YoloRecognizer(task, LABELS[task], conf=conf, iou=iou)


def run_source(
    recognizer: Recognizer,
    source: int | Path,
    *,
    display: bool = True,
    output: Path | None = None,
    every: int | None = None,
    max_frames: int | None = None,
) -> None:
    if every is not None and (output is None or every < 1):
        raise ValueError("Sampling needs an output directory and a positive interval")
    if max_frames is not None and max_frames < 1:
        raise ValueError("The frame limit must be positive")

    camera = isinstance(source, int)
    log = None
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

        if output is not None:
            output.mkdir(parents=True)  # Refuse to overwrite prior evidence.
            log = (output / "frames.jsonl").open("w", encoding="utf-8")

        if display:
            cv.namedWindow(WINDOW, cv.WINDOW_NORMAL)
            window_opened = True

        recognizer.predict(frame)  # Untimed warm-up so frame 0 does not skew timing.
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
                record = {"frame": index, "ms": round(latency, 2), "predictions": predictions}
                print(json.dumps(record, default=float), file=log)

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
                return

            index += 1
            if max_frames is not None and index >= max_frames:
                return
            ok, frame = capture.read()

        if camera:
            raise OSError(f"Camera {source} stopped delivering frames")
    finally:
        capture.release()
        try:
            if log is not None:
                log.close()
            if output is not None and latencies:
                _write_summary(output, source, latencies, detected, perf_counter() - started)
        finally:
            if window_opened and not _window_closed():
                cv.destroyWindow(WINDOW)


def annotate(frame: np.ndarray, result: RecognitionResult) -> np.ndarray:
    """Draw every detection in input coordinates, keeping the original for evidence."""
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
    """Show speed on the preview only, so saved evidence stays unmarked."""
    shown = image.copy()
    text = f"{fps:.1f} FPS | {latency:.1f} ms"
    scale = max(0.5, min(image.shape[:2]) / 900)
    cv.putText(shown, text, (10, int(28 * scale) + 4), cv.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv.LINE_AA)
    cv.putText(shown, text, (10, int(28 * scale) + 4), cv.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv.LINE_AA)
    return shown


def _write_summary(directory, source, latencies, detected, seconds):
    summary = {
        "source": str(source),
        "frames": len(latencies),
        "frames_with_detection": detected,
        "mean_ms": statistics.mean(latencies),
        "median_ms": statistics.median(latencies),
        "max_ms": max(latencies),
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
    parser.add_argument("--every", type=int, help="save every N-th frame pair to --output")
    parser.add_argument("--frames", type=int, help="stop after this many frames")
    parser.add_argument("--no-display", action="store_true", help="no preview window")
    args = parser.parse_args(argv)

    if args.no_display and args.video is None and args.frames is None:
        parser.error("--no-display with a camera needs --frames")

    try:
        run_source(
            load_yolo(args.task, args.conf, args.iou),
            args.video if args.video is not None else args.camera,
            display=not args.no_display,
            output=args.output,
            every=args.every,
            max_frames=args.frames,
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
