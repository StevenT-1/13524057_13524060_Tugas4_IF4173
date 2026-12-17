"""Rectify a single playing card and compare its HOG with training means."""

from pathlib import Path

import cv2 as cv
import numpy as np

from recognition.classical import validate_bgr_image
from recognition.common import Prediction, RecognitionResult

MODEL = Path(__file__).resolve().parents[3] / "artifacts" / "classical" / "cards.npz"
# The official IDs follow alphabetical order, including 10 before 2.
RANKS = "10 2 3 4 5 6 7 8 9 A J K Q".split()
LABELS = tuple(rank + suit for rank in RANKS for suit in "CDHS")

MIN_BRIGHTNESS = 100
MAX_SATURATION = 40
MAX_LOCAL_CONTRAST = 25
MIN_AREA_FRACTION = 0.01
POLYGON_TOLERANCE_FRACTION = 0.02

CARD_WIDTH_PX, CARD_HEIGHT_PX = 192, 288
HOG_WIDTH_PX, HOG_HEIGHT_PX = CARD_WIDTH_PX // 2, CARD_HEIGHT_PX // 2
CELL_PX = 8
ORIENTATION_BINS = 9
NORM_FLOOR = 1000
CARD_DIM = (HOG_HEIGHT_PX // CELL_PX) * (HOG_WIDTH_PX // CELL_PX) * ORIENTATION_BINS


class CardRecognizer:
    """Use tolerant localization and one saved prototype per complete label."""

    def __init__(self, model: Path = MODEL):
        with np.load(model, allow_pickle=False) as data:
            self.centers = data["centers"]
            if (
                tuple(data["labels"]) != LABELS
                or self.centers.shape != (len(LABELS), CARD_DIM)
                or not np.isfinite(self.centers).all()
            ):
                raise ValueError("Incompatible card model")

    def predict(
        self,
        image: np.ndarray,
        *,
        include_intermediates: bool = False,
    ) -> RecognitionResult:
        validate_bgr_image(image)

        mask = paper_mask(image)
        corners = card_outline(mask)
        views = {"paper": mask} if include_intermediates else {}
        if corners is None:
            return RecognitionResult([], views)

        card = rectify(image, corners)

        if include_intermediates:
            outline = [corners.astype(int)]
            views["outline"] = cv.polylines(image.copy(), outline, True, (0, 200, 0), 3)
            views["rectified"] = card

        descriptor = card_descriptor(card)
        if not descriptor.any():
            return RecognitionResult([], views)

        label = classify(descriptor, self.centers)
        return RecognitionResult([Prediction(label)], views)


def paper_mask(image):
    """Find bright, nearly neutral paper while excluding textured backgrounds."""
    hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
    bright_neutral = cv.inRange(hsv, (0, 0, MIN_BRIGHTNESS), (179, MAX_SATURATION, 255))

    # Local max minus min distinguishes smooth paper from gray stones.
    kernel = np.ones((3, 3), np.uint8)
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    contrast = cv.morphologyEx(gray, cv.MORPH_GRADIENT, kernel)
    smooth = cv.inRange(contrast, 0, MAX_LOCAL_CONTRAST)
    paper = bright_neutral & smooth

    # A cross fits narrow diagonal margins better than a full square.
    cross = cv.getStructuringElement(cv.MORPH_CROSS, (3, 3))
    return cv.morphologyEx(paper, cv.MORPH_OPEN, cross)


def card_outline(mask):
    """Return four cyclic (x, y) corners in input pixels, or None."""
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # A broken border can span the card but enclose little area.
    hulls = [cv.convexHull(contour) for contour in contours]
    hull = max(hulls, key=cv.contourArea)
    if cv.contourArea(hull) < MIN_AREA_FRACTION * mask.size:
        return None
    return outline_corners(hull)


def outline_corners(hull):
    perimeter = cv.arcLength(hull, True)
    tolerance = POLYGON_TOLERANCE_FRACTION * perimeter
    polygon = cv.approxPolyDP(hull, tolerance, True)
    if len(polygon) == 4:
        return polygon.reshape(4, 2).astype(np.float32)

    # Fall back to the smallest rotated rectangle enclosing the selected region.
    rectangle = cv.minAreaRect(hull)
    return cv.boxPoints(rectangle)


def rectify(image, corners):
    """Warp the cyclic outline to portrait orientation, either end up."""
    first_edge = np.linalg.norm(corners[1] - corners[0])
    second_edge = np.linalg.norm(corners[2] - corners[1])
    if first_edge > second_edge:
        # Shift the starting corner without reversing the winding.
        corners = np.roll(corners, 1, axis=0)

    # The first edge maps to the top. Targets are inclusive pixel coordinates.
    right = CARD_WIDTH_PX - 1
    bottom = CARD_HEIGHT_PX - 1
    target = np.float32([[0, 0], [right, 0], [right, bottom], [0, bottom]])

    transform = cv.getPerspectiveTransform(corners, target)
    return cv.warpPerspective(image, transform, (CARD_WIDTH_PX, CARD_HEIGHT_PX))


def card_descriptor(card):
    """Sum two flat descriptors ordered by cell row, column and bin (18 × 12 × 9)."""
    resized = cv.resize(card, (HOG_WIDTH_PX, HOG_HEIGHT_PX))
    gray = cv.cvtColor(resized, cv.COLOR_BGR2GRAY)

    # A half-turn exchanges the two terms, leaving their sum unchanged.
    original = cell_hog(gray)
    upside_down = cv.rotate(gray, cv.ROTATE_180)
    return original + cell_hog(upside_down)


def cell_hog(gray):
    """One magnitude-weighted histogram of unsigned gradients per 8x8 cell."""
    dx = cv.Sobel(gray, cv.CV_32F, 1, 0)
    dy = cv.Sobel(gray, cv.CV_32F, 0, 1)

    magnitude, degrees = cv.cartToPolar(dx, dy, angleInDegrees=True)

    # Round to one direction per pixel. Opposite gradients share a bin.
    bin_width = 180 / ORIENTATION_BINS
    nearest_bin = np.rint(degrees / bin_width).astype(int)
    direction = nearest_bin % ORIENTATION_BINS

    rows, cols = gray.shape
    cell_rows, cell_cols = rows // CELL_PX, cols // CELL_PX
    y, x = np.indices(gray.shape)
    cell_index = (y // CELL_PX) * cell_cols + x // CELL_PX

    # Flatten (cell, direction) so bincount sums magnitudes for each pair.
    indices = cell_index * ORIENTATION_BINS + direction
    count = cell_rows * cell_cols * ORIENTATION_BINS
    votes = np.bincount(indices.ravel(), magnitude.ravel(), minlength=count)
    histograms = votes.reshape(-1, ORIENTATION_BINS)

    # A soft norm floor keeps weak shading from competing with printed edges.
    squared_lengths = (histograms**2).sum(axis=1, keepdims=True)
    norms = np.sqrt(squared_lengths + NORM_FLOOR**2)
    normalized = histograms / norms
    return normalized.ravel().astype(np.float32)


def classify(descriptor, centers):
    """Choose the closest mean in dataset label order, breaking ties by first row."""
    squared_distances = np.sum((centers - descriptor) ** 2, axis=1)
    return LABELS[squared_distances.argmin()]
