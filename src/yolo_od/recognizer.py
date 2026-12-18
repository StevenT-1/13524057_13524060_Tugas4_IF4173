import numpy as np

from recognition.classical import validate_bgr_image
from recognition.common import Prediction, RecognitionResult

from .dataset import ROOT
from .inference import thresholds


class YoloRecognizer:
    def __init__(self, task, labels=None, *, conf=None, iou=None, max_det=300):
        from ultralytics import YOLO

        path = ROOT / "models" / task / "best.pt"
        if not path.exists():
            raise FileNotFoundError(f"Missing YOLO weights: {path}")

        saved = thresholds(task)
        self.conf = saved["conf"] if conf is None else conf
        self.iou = saved["iou"] if iou is None else iou
        self.max_det = max_det
        self.model = YOLO(str(path))

        names = self.model.names
        if labels is not None and tuple(names[i] for i in sorted(names)) != tuple(labels):
            raise ValueError(f"{path.name} classes do not match the {task} labels")

    def predict(self, image: np.ndarray, *, include_intermediates: bool = False) -> RecognitionResult:
        validate_bgr_image(image)
        result = self.model.predict(
            image, conf=self.conf, iou=self.iou, max_det=self.max_det, verbose=False
        )[0]
        predictions = [
            Prediction(result.names[int(cls)], float(score), tuple(float(v) for v in box))
            for cls, score, box in zip(
                result.boxes.cls.tolist(), result.boxes.conf.tolist(), result.boxes.xyxy.tolist()
            )
        ]
        predictions.sort(key=lambda p: p.confidence, reverse=True)
        return RecognitionResult(predictions)
