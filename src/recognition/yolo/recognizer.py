import json

import numpy as np

from recognition import PROJECT_ROOT
from recognition.common import Prediction, RecognitionResult, validate_bgr_image

THRESHOLDS = PROJECT_ROOT / "configs" / "thresholds.json"


def thresholds(task):
    saved = json.loads(THRESHOLDS.read_text(encoding="utf-8"))
    values = saved.get(task) if isinstance(saved, dict) else None
    for key in ("conf", "iou"):
        value = values.get(key) if isinstance(values, dict) else None
        if type(value) not in (int, float) or not 0 < value <= 1:
            raise ValueError(f"Missing or invalid {task} {key} in {THRESHOLDS}")
    return values


def load_weights(task):
    from ultralytics import YOLO

    path = PROJECT_ROOT / "models" / task / "best.pt"
    if not path.exists():
        raise FileNotFoundError(f"Missing YOLO weights: {path}")
    return YOLO(str(path))


class YoloRecognizer:
    def __init__(self, task, labels=None, *, conf=None, iou=None, max_det=300, device=None):
        saved = thresholds(task) if conf is None or iou is None else {}
        self.task = task
        self.device = device
        self.conf = saved["conf"] if conf is None else conf
        self.iou = saved["iou"] if iou is None else iou
        self.max_det = max_det
        self.model = load_weights(task)

        names = self.model.names
        if labels is not None and tuple(names[i] for i in sorted(names)) != tuple(labels):
            raise ValueError(f"best.pt classes do not match the {task} labels")

    def predict(self, image: np.ndarray, *, include_intermediates: bool = False) -> RecognitionResult:
        validate_bgr_image(image)
        result = self.model.predict(
            image, device=self.device, conf=self.conf, iou=self.iou, max_det=self.max_det, verbose=False
        )[0]
        predictions = [
            Prediction(result.names[int(cls)], float(score), tuple(float(v) for v in box))
            for cls, score, box in zip(
                result.boxes.cls.tolist(), result.boxes.conf.tolist(), result.boxes.xyxy.tolist()
            )
        ]
        predictions.sort(key=lambda p: p.confidence, reverse=True)
        return RecognitionResult(predictions)
