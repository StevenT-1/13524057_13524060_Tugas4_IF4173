"""Section F camera and video processing for either loaded YOLO recognizer."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np

from recognition.common import RecognitionResult, Recognizer

WINDOW = "Recognition (Q/Esc to quit, S to save when enabled)"


def run_source(
    recognizer: Recognizer,
    source: int | Path,
    *,
    display: bool = True,
    output: Path | None = None,
    every: int | None = None,
) -> None:
    """Preview one source. Save paired frames on S or every N frames."""
    if every is not None and (output is None or every < 1):
        raise ValueError("Sampling needs an output directory and a positive interval")

    camera = isinstance(source, int)
    log = None
    window_opened = False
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

        index = 0
        while ok:
            result = recognizer.predict(frame)
            annotated = annotate(frame, result)

            if log is not None:
                predictions = [vars(prediction) for prediction in result.predictions]
                record = {"frame": index, "predictions": predictions}
                print(json.dumps(record, default=float), file=log)

            key = -1
            if display:
                cv.imshow(WINDOW, annotated)
                key = cv.waitKey(1) & 0xFF

            sampled = every is not None and index % every == 0
            if output is not None and (key in (ord("s"), ord("S")) or sampled):
                _save_pair(output, index, frame, annotated)

            if display and (key in (27, ord("q"), ord("Q")) or _window_closed()):
                return

            index += 1
            ok, frame = capture.read()

        if camera:
            raise OSError(f"Camera {source} stopped delivering frames")
    finally:
        capture.release()
        try:
            if log is not None:
                log.close()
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


def _save_pair(directory, index, frame, annotated):
    for name, image in (("original", frame), ("annotated", annotated)):
        path = directory / f"{index:06d}_{name}.png"
        if not cv.imwrite(str(path), image):
            raise OSError(f"Could not write {path}")


def _window_closed():
    try:
        return cv.getWindowProperty(WINDOW, cv.WND_PROP_VISIBLE) < 1
    except cv.error:
        # Some backends remove the window handle as soon as X is clicked.
        return True
