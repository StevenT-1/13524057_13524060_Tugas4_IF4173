"""Reproduce the selected classical fits in a fresh output file."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

from recognition.classical import cards, rps
from recognition.dataset import official_samples, read_image

VOCABULARY_SIZE = 128
SAMPLING_STRIDE = 32
KMEANS_ITERATIONS = 20
TRAINING_SEED = 4073
RIDGE_PENALTY = 0.1


def train_rps(output):
    directory, rows = official_samples("rps", "train")
    patches_by_view = []
    targets = []
    for row in rows:
        image = read_image(directory / row["filename"])
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        # The seeded fit expects each original immediately followed by its mirror.
        for view in (gray, cv.flip(gray, 1)):
            patches_by_view.append(rps.multiscale_hog(view))
            targets.append(int(row["class_id"]))

    centers = fit_vocabulary(patches_by_view)
    patch_weights = rps.equal_scale_weights()
    # Each of the 966 views uses all 995 patches for its VLAD descriptor.
    view_vectors = np.array(
        [rps.vlad(patches, centers, patch_weights) for patches in patches_by_view]
    )
    weights = fit_ridge(view_vectors, targets)

    np.savez_compressed(
        output,
        centers=centers,
        weights=weights,
        labels=rps.LABELS,
        pooling="equal_scales",
        spatial="bilinear",
    )


def fit_vocabulary(patches_by_view):
    # Restart the stride at the first patch of every view.
    vocabulary_sample = np.vstack(
        [patches[::SAMPLING_STRIDE] for patches in patches_by_view]
    )

    criteria = (cv.TERM_CRITERIA_MAX_ITER, KMEANS_ITERATIONS, 0)
    cv.setRNGSeed(TRAINING_SEED)
    _, _, centers = cv.kmeans(
        vocabulary_sample,
        VOCABULARY_SIZE,
        None,
        criteria,
        1,
        cv.KMEANS_PP_CENTERS,
    )
    return centers


def fit_ridge(view_vectors, targets):
    # Dual ridge solves (X X.T + lambda I) A = Y with one row per view.
    one_hot = np.eye(len(rps.LABELS))[targets]
    gram = view_vectors @ view_vectors.T
    regularized = gram + RIDGE_PENALTY * np.eye(len(gram))
    dual_coefficients = np.linalg.solve(regularized, one_hot)

    # Map back to one weight per VLAD coordinate and class for prediction.
    return view_vectors.T @ dual_coefficients


def train_cards(output):
    directory, rows = official_samples("cards", "train")
    descriptors = {label: [] for label in cards.LABELS}
    for row in rows:
        path = directory / row["filename"]
        image = read_image(path)
        corners = training_outline(image)
        if corners is None:
            raise ValueError(f"No card found in {path}")
        card = cards.rectify(image, corners)
        descriptor = cards.card_descriptor(card)
        descriptors[row["class_name"]].append(descriptor)

    # The row index in the artifact is the official class ID.
    centers = []
    for label in cards.LABELS:
        centers.append(np.mean(descriptors[label], axis=0))
    np.savez_compressed(output, centers=np.array(centers), labels=cards.LABELS)


def training_outline(image):
    """Reproduce exact-channel crops used to fit the saved card prototypes."""
    blue, green, red = cv.split(image)
    neutral = cv.compare(blue, green, cv.CMP_EQ) & cv.compare(red, green, cv.CMP_EQ)
    paper = neutral & cv.inRange(green, cards.MIN_BRIGHTNESS, 255)

    square = np.ones((5, 5), np.uint8)
    mask = cv.morphologyEx(paper, cv.MORPH_OPEN, square)
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # Training ranks raw areas before taking the hull. Inference ranks hulls.
    largest = max(contours, key=cv.contourArea)
    if cv.contourArea(largest) < cards.MIN_AREA_FRACTION * mask.size:
        return None
    return cards.outline_corners(cv.convexHull(largest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["rps", "cards"])
    parser.add_argument("output", type=Path, help="new .npz file")
    args = parser.parse_args()
    if args.output.suffix != ".npz" or args.output.exists():
        parser.error("Choose a new .npz file")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.task == "rps":
        train_rps(args.output)
    else:
        train_cards(args.output)
