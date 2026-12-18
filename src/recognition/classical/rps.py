"""Classical gesture recognition with local HOG features and VLAD pooling."""

from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from recognition import PROJECT_ROOT
from recognition.common import Prediction, RecognitionResult, validate_bgr_image
from recognition.dataset import LABELS as TASK_LABELS

MODEL = PROJECT_ROOT / "models" / "rps" / "classical.npz"
LABELS = TASK_LABELS["rps"]

SCALE_SIZES_PX = (96, 160, 224)
DISPLAY_SIZE_PX = 160

CELL_PX = 8
ORIENTATION_BINS = 9
BLOCK_CELLS = 2  # Cells per side.
BLOCK_DIM = BLOCK_CELLS**2 * ORIENTATION_BINS
PATCH_CELLS = 2 * BLOCK_CELLS
PATCH_DIM = PATCH_CELLS**2 * ORIENTATION_BINS


class RPSRecognizer:
    """Load the bilinear HOG vocabulary and ridge weights once."""

    def __init__(self, model: Path = MODEL):
        with np.load(model, allow_pickle=False) as data:
            self.centers = data["centers"]
            self.weights = data["weights"]

            if tuple(data["labels"]) != LABELS:
                raise ValueError("Incompatible RPS model labels")

            if "spatial" not in data or data["spatial"].item() != "bilinear":
                raise ValueError("Incompatible RPS spatial voting")
            if "pooling" not in data or data["pooling"].item() != "equal_scales":
                raise ValueError("Incompatible RPS pooling")

        if (
            self.centers.ndim != 2
            or self.centers.shape[1] != PATCH_DIM
            or not self.centers.size
        ):
            raise ValueError("Incompatible RPS vocabulary shape")
        if self.weights.shape != (self.centers.size, len(LABELS)):
            raise ValueError("Incompatible RPS ridge weights")
        if not np.isfinite(self.centers).all() or not np.isfinite(self.weights).all():
            raise ValueError("Incompatible RPS model values")

        self.patch_weights = equal_scale_weights()

    def predict(
        self,
        image: np.ndarray,
        *,
        include_intermediates: bool = False,
    ) -> RecognitionResult:
        validate_bgr_image(image)

        views = {}
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        patches = multiscale_hog(gray, views if include_intermediates else None)
        if not patches.any():
            return RecognitionResult([], views)

        vlad_descriptor = vlad(patches, self.centers, self.patch_weights)
        scores = vlad_descriptor @ self.weights
        label = LABELS[scores.argmax()]
        return RecognitionResult([Prediction(label)], views)


def multiscale_hog(gray: np.ndarray, views: dict | None = None) -> np.ndarray:
    """Return 995 rows of 144 features in scale order, then row-major order."""
    # A 2x2 block can start at three positions per axis inside a 4x4 patch.
    origins_per_side = PATCH_CELLS - BLOCK_CELLS + 1
    patch_window = (origins_per_side, origins_per_side)

    patches_by_scale = []
    for size in SCALE_SIZES_PX:
        resized = cv.resize(gray, (size, size), interpolation=cv.INTER_AREA)
        blocks = hog_blocks(resized)

        # (patch row, patch col, feature, block row, block col)
        # Origins 0 and 2 on each axis select four non-overlapping blocks.
        windows = sliding_window_view(blocks, patch_window, axis=(0, 1))
        corner_blocks = windows[..., ::BLOCK_CELLS, ::BLOCK_CELLS]

        # The fitted vocabulary interleaves four corners per feature.
        patches = corner_blocks.reshape(-1, PATCH_DIM)
        patches_by_scale.append(patches)

        if views is not None and size == DISPLAY_SIZE_PX:
            views["grayscale"] = resized
            views["hog"] = draw_hog(blocks)

    return np.vstack(patches_by_scale)


def hog_blocks(gray: np.ndarray) -> np.ndarray:
    """Return a grid of 36-value descriptors for overlapping 2x2-cell blocks."""
    dx = cv.Sobel(gray, cv.CV_32F, 1, 0, ksize=1)
    dy = cv.Sobel(gray, cv.CV_32F, 0, 1, ksize=1)

    magnitude, degrees = cv.cartToPolar(dx, dy, angleInDegrees=True)
    cells = _cell_histograms(magnitude, degrees)

    # Window axes come last, so each bin's four cell values stay adjacent.
    block_window = (BLOCK_CELLS, BLOCK_CELLS)
    windows = sliding_window_view(cells, block_window, axis=(0, 1))
    block_rows, block_cols = windows.shape[:2]
    blocks = windows.reshape(block_rows, block_cols, BLOCK_DIM)

    # One norm per block. The offset keeps flat blocks at zero.
    squared_lengths = (blocks**2).sum(axis=2, keepdims=True)
    norms = np.sqrt(squared_lengths + 1)
    return blocks / norms


def _cell_histograms(magnitude, degrees):
    """Return (cell row, cell column, orientation) magnitude sums."""
    rows, cols = magnitude.shape

    # Each pixel votes in two consecutive orientation bins. Bin 9 wraps
    # to bin 0 because opposite gradients represent the same edge.
    bin_width = 180 / ORIENTATION_BINS
    position = degrees.ravel() / bin_width
    lower = position.astype(int)
    upper_fraction = position - lower
    strength = magnitude.ravel()

    pixels = np.arange(rows * cols)
    votes = np.zeros((rows * cols, ORIENTATION_BINS), dtype=np.float32)
    votes[pixels, lower % ORIENTATION_BINS] = strength * (1 - upper_fraction)
    votes[pixels, (lower + 1) % ORIENTATION_BINS] = strength * upper_fraction

    # Make one contiguous image per orientation for matrix multiplication.
    pixel_histograms = votes.reshape(rows, cols, ORIENTATION_BINS)
    pixel_planes = np.moveaxis(pixel_histograms, -1, 0).copy()

    # Each bin goes from pixels to cells along rows, then columns.
    row_weights = spatial_votes(rows)
    column_weights = spatial_votes(cols)
    pooled_rows = row_weights @ pixel_planes
    cell_planes = pooled_rows @ column_weights.T
    return np.moveaxis(cell_planes, 0, -1)


@lru_cache(maxsize=6)
def spatial_votes(size: int) -> np.ndarray:
    """Return a (cells, pixels) matrix along one axis. Each column sums to one."""
    # Measure pixel centers in cell units with the first cell center at zero.
    pixel_centers = (np.arange(size) + 0.5) / CELL_PX - 0.5
    cell_centers = np.arange(size // CELL_PX)[:, None]

    # Broadcast one row per cell against one column per pixel.
    distance = abs(cell_centers - pixel_centers)
    weights = np.maximum(1 - distance, 0)

    # Keep all of a border pixel's vote in the visible grid.
    total_per_pixel = weights.sum(axis=0)
    return (weights / total_per_pixel).astype(np.float32)


def equal_scale_weights() -> np.ndarray:
    """Return one weight per patch, summing to one within each scale."""
    # The three grids have 81, 289 and 625 patches. Give each grid equal weight.
    weights = []
    for size in SCALE_SIZES_PX:
        cells_per_side = size // CELL_PX
        origins_per_side = cells_per_side - PATCH_CELLS + 1
        patch_count = origins_per_side**2
        weight_per_patch = 1 / patch_count
        weights.append(np.full(patch_count, weight_per_patch, dtype=np.float32))
    return np.concatenate(weights)


def vlad(
    patches: np.ndarray, centers: np.ndarray, patch_weights: np.ndarray
) -> np.ndarray:
    """Sum local descriptor residuals by nearest training center."""
    # ||p - c||Ã‚Â² = ||p||Ã‚Â² + ||c||Ã‚Â² - 2 pÃ‚Â·c. The first term is the same
    # for every center, so omitting it preserves the nearest center.
    center_norms_squared = (centers**2).sum(axis=1)
    twice_dot_products = (2 * patches) @ centers.T
    relative_distances = center_norms_squared - twice_dot_products
    center_ids = relative_distances.argmin(axis=1)

    patch_residuals = patches - centers[center_ids]
    patch_residuals *= patch_weights[:, None]

    # add.at accumulates every patch, even with repeated center indices.
    residuals = np.zeros_like(centers)
    np.add.at(residuals, center_ids, patch_residuals)

    # Compress repeated textures before normalizing across all centers.
    signed_roots = np.sign(residuals) * np.sqrt(abs(residuals))
    vector = signed_roots.ravel()
    length = np.linalg.norm(vector)
    return vector / max(length, 1e-12)


def draw_hog(blocks: np.ndarray) -> np.ndarray:
    """Show the strongest edge in each cell of the non-overlapping blocks."""
    non_overlapping = blocks[::BLOCK_CELLS, ::BLOCK_CELLS]
    rows, cols = non_overlapping.shape[:2]
    block_cells = non_overlapping.reshape(
        rows, cols, ORIENTATION_BINS, BLOCK_CELLS, BLOCK_CELLS
    )

    # Pair each block coordinate with the corresponding within-block offset.
    grid = block_cells.transpose(0, 3, 1, 4, 2)
    cells = grid.reshape(rows * BLOCK_CELLS, cols * BLOCK_CELLS, ORIENTATION_BINS)

    cell_rows, cell_cols = cells.shape[:2]
    tile_px = 16
    midpoint = tile_px // 2
    radius = midpoint - 1
    canvas = np.zeros((cell_rows * tile_px, cell_cols * tile_px), np.uint8)

    for (row, col), index in np.ndenumerate(cells.argmax(axis=2)):
        # Edges run perpendicular to image gradients.
        angle = index * np.pi / ORIENTATION_BINS
        dx = round(-radius * np.sin(angle))
        dy = round(radius * np.cos(angle))
        x = tile_px * col + midpoint
        y = tile_px * row + midpoint
        brightness = round(255 * float(cells[row, col, index]))
        cv.line(canvas, (x - dx, y - dy), (x + dx, y + dy), brightness, 2, cv.LINE_AA)

    return canvas
