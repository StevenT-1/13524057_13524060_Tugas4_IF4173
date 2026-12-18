import json
import time
from functools import lru_cache

import cv2
from ultralytics import YOLO

from .dataset import ROOT

THRESHOLDS = ROOT / "configs" / "thresholds.json"


def thresholds(task):
    if THRESHOLDS.exists():
        saved = json.loads(THRESHOLDS.read_text())
        if task in saved:
            return saved[task]
    return {"conf": 0.25, "iou": 0.7}


@lru_cache(maxsize=None)
def load_model(task):
    path = ROOT / "models" / task / "best.pt"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Train the model first.")
    return YOLO(str(path))


def predict(task, image, conf=None, iou=None):
    model = load_model(task)
    saved = thresholds(task)
    start = time.perf_counter()
    result = model.predict(image, conf=saved["conf"] if conf is None else conf,
                           iou=saved["iou"] if iou is None else iou,
                           verbose=False)[0]
    boxes = [
        {"class_id": int(c), "label": result.names[int(c)],
         "confidence": float(s), "box": [int(v) for v in xyxy]}
        for c, s, xyxy in zip(result.boxes.cls, result.boxes.conf, result.boxes.xyxy)
    ]
    elapsed = (time.perf_counter() - start) * 1000
    boxes.sort(key=lambda d: d["confidence"], reverse=True)
    return {"detections": boxes, "time_ms": elapsed}


def draw(image, detections):
    out = image.copy()
    for d in detections:
        x1, y1, x2, y2 = d["box"]
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 180, 0), 2)
        cv2.putText(out, f"{d['label']} {d['confidence']:.2f}", (x1, max(y1 - 6, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 180, 0), 2)
    return out
