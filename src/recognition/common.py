"""Shared image inference contract for classical and YOLO recognizers."""

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


def validate_bgr_image(image: np.ndarray) -> None:
    """Check the shared input contract before calling OpenCV."""
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or not image.size
    ):
        raise ValueError("Expected a nonempty H x W x 3 BGR uint8 image")


@dataclass
class Prediction:
    """An official dataset class name, with optional confidence and location.

    Use the exact names and class mappings from each dataset's `data.yaml`,
    including case. Confidence, when provided, is in [0, 1]. Bounding boxes
    use (x1, y1, x2, y2) pixel coordinates in the original input image.
    """

    label: str
    confidence: float | None = None
    bbox: tuple[float, float, float, float] | None = None


@dataclass
class RecognitionResult:
    """Predictions and optional named, display-ready grayscale or BGR uint8 images.

    Classical recognition returns at most one prediction. YOLO returns zero
    or more postprocessed detections in descending confidence order, each
    with a confidence and bounding box. An empty prediction list represents
    an expected recognition or detection failure.
    """

    predictions: list[Prediction]
    intermediates: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def label(self) -> str | None:
        """Return the primary prediction's label, or None for an empty result."""
        if not self.predictions:
            return None
        return self.predictions[0].label


class Recognizer(Protocol):
    """Image inference for callers such as the GUI and evaluation runner.

    Train and load fitted artifacts outside individual inference calls.
    Keep recognition independent of GUI code, evaluation metrics, report
    generation, and filesystem result exports.
    """

    def predict(
        self,
        image: np.ndarray,
        *,
        include_intermediates: bool = False,
    ) -> RecognitionResult:
        """Read a nonempty OpenCV BGR uint8 array of shape (H, W, 3) without modifying it.

        Use only image contents for inference. Filenames, ordering, ground-truth
        labels, bounding-box annotations, and other identity or location metadata
        are excluded. Surface missing artifacts, invalid inputs, and unexpected
        implementation errors as errors.

        Collect optional visualizations only when requested. This flag must
        leave recognition decisions unchanged.
        """
        ...
