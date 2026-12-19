"""Reproduce alignment, coverage and mask comparisons without changing the saved model."""

import random
from collections import defaultdict

import cv2 as cv
import numpy as np

from recognition.classical import cards
from recognition.classical.train import TRAINING_SEED, training_outline
from recognition.dataset import official_samples, read_image
from recognition.metrics import classification


def corners(card):
    gray = cv.cvtColor(card, cv.COLOR_BGR2GRAY)
    return cards.cell_hog(gray[:72, :32]) + cards.cell_hog(gray[::-1, ::-1][:72, :32])


def alternatives(image):
    points = training_outline(image)
    if points is None:
        return None
    # The rectangle baseline needs the contour before polygon approximation.
    b, g, r = cv.split(image)
    mask = ((b == g) & (r == g) & (g >= cards.MIN_BRIGHTNESS)).astype("uint8")
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((5, 5), "uint8"))
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    rectangle = cv.boxPoints(cv.minAreaRect(max(contours, key=cv.contourArea)))
    rotated = cards.rectify(image, rectangle)
    return (corners(rotated), cards.card_descriptor(rotated),
            corners(cards.rectify(image, points)))


def exact(image, centers):
    points = training_outline(image)
    if points is None:
        return None
    vector = cards.card_descriptor(cards.rectify(image, points))
    return cards.classify(vector, centers) if vector.any() else None


def changes(image, rng):
    yield "warm", cv.transform(image, np.diag([.88, .95, 1.]))
    ok, data = cv.imencode(".jpg", image, [cv.IMWRITE_JPEG_QUALITY, 75])
    if not ok:
        raise ValueError("JPEG encoding failed")
    yield "jpeg", cv.imdecode(data, cv.IMREAD_COLOR)
    yield "noise", cv.add(image, rng.normal(0, 6, image.shape).astype("f"), dtype=cv.CV_8U)
    yield "dim", cv.convertScaleAbs(image, alpha=.75)


def small_faces(image, model):
    # Keep the recognizer's thresholds but replace its cross with a square.
    hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
    neutral = cv.inRange(hsv, (0, 0, cards.MIN_BRIGHTNESS), (179, cards.MAX_SATURATION, 255))
    square = np.ones((3, 3), "uint8")
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    contrast = cv.morphologyEx(gray, cv.MORPH_GRADIENT, square)
    smooth = cv.inRange(contrast, 0, cards.MAX_LOCAL_CONTRAST)
    mask = cv.morphologyEx(neutral & smooth, cv.MORPH_OPEN, square)
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    largest = max(contours, key=cv.contourArea, default=None)
    raw = None
    if largest is not None and cv.contourArea(largest) >= cards.MIN_AREA_FRACTION * mask.size:
        raw = cards.outline_corners(cv.convexHull(largest))
    for box in (raw, cards.card_outline(mask)):
        if box is None:
            yield None
        else:
            yield cards.classify(cards.card_descriptor(cards.rectify(image, box)), model.centers)
    yield model.predict(image).label


def main():
    cv.setNumThreads(1)
    model = cards.CardRecognizer()
    directory, rows = official_samples("cards", "train")
    faces = [r for r in rows if r["rank"] in ("J", "Q", "K")]
    faces.sort(key=lambda r: float(r["width_norm"]) * float(r["height_norm"]))
    hits = np.zeros(3, int)
    for row in faces[:180]:
        labels = small_faces(read_image(directory / row["filename"]), model)
        hits += [label == row["class_name"] for label in labels]
    print("small faces: square area / square hull / cross hull", hits)
    groups = {label: [] for label in cards.LABELS}
    for row in rows:
        x = alternatives(read_image(directory / row["filename"]))
        if x is None:
            raise ValueError(row["filename"])
        groups[row["class_name"]].append(x)
    methods = ("rectangle corner", "rectangle whole", "perspective corner")
    centers = [np.array([np.mean([x[i] for x in group], axis=0) for group in groups.values()])
               for i in range(len(methods))]
    directory, rows = official_samples("cards", "valid")
    sampler = random.Random(TRAINING_SEED)
    rng = np.random.default_rng(TRAINING_SEED)
    chosen = set()
    for label in cards.LABELS:
        chosen.update(sampler.sample([r["filename"] for r in rows if r["class_name"] == label], 4))
    results = defaultdict(list)
    for row in rows:
        name, truth = row["filename"], row["class_name"]
        image = read_image(directory / name)
        x = alternatives(image)
        for i, key in enumerate(methods):
            prediction = None if x is None else cards.classify(x[i], centers[i])
            results[key].append((truth, prediction))
        cases = [("original", image)]
        if name in chosen:
            cases.extend(changes(image, rng))
        for condition, view in cases:
            results[condition + " exact"].append((truth, exact(view, model.centers)))
            results[condition + " tolerant"].append((truth, model.predict(view).label))
    for method, pairs in results.items():
        matrix, f1 = classification(pairs, cards.LABELS)
        print(method, matrix.trace(), "/", len(pairs), "missing", matrix[:, -1].sum(),
              "macro F1", round(f1.mean(), 4))


if __name__ == "__main__":
    main()
