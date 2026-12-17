"""Classical rock-paper-scissors and playing-card recognition."""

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
