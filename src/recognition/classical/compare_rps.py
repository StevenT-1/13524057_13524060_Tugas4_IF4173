"""Reproduce the gesture comparisons in the report. No fitted files are written."""

import csv

import cv2 as cv
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from recognition import PROJECT_ROOT
from recognition.classical import rps, train
from recognition.dataset import official_samples, read_image


def hard_blocks(gray):
    """Keep the two orientation votes, but assign a pixel to one spatial cell."""
    dx = cv.Sobel(gray, cv.CV_32F, 1, 0, ksize=1)
    dy = cv.Sobel(gray, cv.CV_32F, 0, 1, ksize=1)
    mag, angle = cv.cartToPolar(dx, dy, angleInDegrees=True)
    y, x = np.indices(gray.shape)
    n = len(gray) // 8
    base = 9 * ((y // 8) * n + x // 8)
    pos = angle / 20
    low = pos.astype(int)
    frac = pos - low
    votes = np.bincount((base + low % 9).ravel(), (mag * (1 - frac)).ravel(), minlength=n*n*9)
    votes += np.bincount((base + (low+1) % 9).ravel(), (mag * frac).ravel(), minlength=n*n*9)
    cells = votes.astype(np.float32).reshape(n, n, 9)
    blocks = sliding_window_view(cells, (2, 2), axis=(0, 1)).reshape(n-1, n-1, 36)
    return blocks / np.sqrt((blocks**2).sum(axis=2, keepdims=True) + 1)


def hard_patches(gray):
    parts = []
    for size in rps.SCALE_SIZES_PX:
        blocks = hard_blocks(cv.resize(gray, (size, size), interpolation=cv.INTER_AREA))
        windows = sliding_window_view(blocks, (3, 3), axis=(0, 1))
        parts.append(windows[..., ::2, ::2].reshape(-1, rps.PATCH_DIM))
    return np.vstack(parts)


def bounds(row):
    h, w = int(row["image_height"]), int(row["image_width"])
    cx, cy = float(row["x_center"]) * w, float(row["y_center"]) * h
    dx, dy = float(row["width_norm"]) * w / 2, float(row["height_norm"]) * h / 2
    x, y = max(0, round(cx-dx)), max(0, round(cy-dy))
    right, bottom = min(w, round(cx+dx)), min(h, round(cy+dy))
    return x, y, right, bottom


def square(box, shape):
    x, y, right, bottom = box
    h, w = shape[:2]
    side = min(max(right-x, bottom-y), w, h)
    left = max(0, min((x+right-side)//2, w-side))
    top = max(0, min((y+bottom-side)//2, h-side))
    return left, top, left+side, top+side


def region(gray, box):
    x, y, right, bottom = box
    return gray[y:bottom, x:right]


def context(image):
    parts = []
    for size in rps.SCALE_SIZES_PX:
        n = size // 8
        thumb = cv.resize(image, (n, n), interpolation=cv.INTER_AREA)
        chroma = cv.cvtColor(thumb, cv.COLOR_BGR2YCrCb)[:, :, 1:]
        windows = sliding_window_view(chroma, (4, 4), axis=(0, 1))
        y, x = np.indices(windows.shape[:2], dtype=np.float32)
        xy = (np.column_stack([x.ravel(), y.ravel()]) + 2) / n
        parts.append(np.column_stack([xy, windows.reshape(len(xy), -1)]))
    return np.column_stack([np.vstack(parts), hard_patches(cv.cvtColor(image, cv.COLOR_BGR2GRAY))])


def automatic_crop(images, rows, n):
    from sklearn.ensemble import RandomForestClassifier

    features, masks, sizes, train_x = [], [], [], []
    for image, row in zip(images[:n], rows[:n], strict=True):
        data = context(image)
        points = data[:, :2] * image.shape[1::-1]
        box = bounds(row)
        features.append(data)
        masks.append(((points >= box[:2]) & (points < box[2:])).all(1))
        crop = region(image, square(box, image.shape))
        sizes.append(len(crop) / min(image.shape[:2]))
        train_x.append(global_hog(cv.cvtColor(crop, cv.COLOR_BGR2GRAY)))
    forest = RandomForestClassifier(n_estimators=40, max_depth=12, min_samples_leaf=10,
                                    random_state=train.TRAINING_SEED, n_jobs=4)
    forest.fit(np.vstack(features)[::4], np.concatenate(masks)[::4])
    forest.n_jobs = 1
    x = np.stack(train_x)
    dual = polynomial(x, [int(r["class_id"]) for r in rows[:n]])
    inside = correct = 0
    ious = []
    for image, row in zip(images[n:], rows[n:], strict=True):
        data = context(image)
        peak = forest.predict_proba(data)[:, 1].argmax()
        u, v = data[peak, :2] * image.shape[1::-1]
        r = np.median(sizes) * min(image.shape[:2]) / 2
        box = square(tuple(round(z) for z in (u-r, v-r, u+r, v+r)), image.shape)
        vec = global_hog(cv.cvtColor(region(image, box), cv.COLOR_BGR2GRAY))
        prediction = ((vec @ x.T / 121)**4 @ dual).argmax()
        # Validation annotations enter only after the prediction.
        correct += prediction == int(row["class_id"])
        a, b, c, d = bounds(row)
        inside += a <= u < c and b <= v < d
        l, t, right, bottom = box
        area = max(0, min(c, right)-max(a, l)) * max(0, min(d, bottom)-max(b, t))
        ious.append(area / ((c-a)*(d-b) + (right-l)*(bottom-t) - area))
    print("valid peak inside / median IoU / IoU >= .5 / correct",
          inside, np.median(ious), sum(i >= .5 for i in ious), correct)


def global_hog(gray):
    return hard_blocks(cv.resize(gray, (96, 96), interpolation=cv.INTER_AREA)).ravel()


def polynomial(x, labels):
    # This comparison uses a fourth-degree kernel instead of the linear VLAD fit.
    kernel = (x @ x.T / 121) ** 4
    targets = np.eye(len(rps.LABELS))[labels]
    return np.linalg.solve(kernel + train.RIDGE_PENALTY * np.eye(len(x)), targets)


def location(images, rows, labels, n):
    rng = np.random.default_rng(train.TRAINING_SEED)
    held = np.zeros(n, bool)
    for k in range(len(rps.LABELS)):
        held[rng.choice(np.flatnonzero(labels[:n] == k), 32, replace=False)] = True
    for key in ("whole", "tight", "square"):
        # Annotation crops are restricted to the training diagnostic.
        views = images
        if key != "whole":
            views = [region(g, bounds(r) if key == "tight" else square(bounds(r), g.shape))
                     for g, r in zip(images[:n], rows, strict=True)]
        x = np.stack([global_hog(g) for g in views])
        a = x[:n][~held]
        dual = polynomial(a, labels[:n][~held])
        pred = ((x[:n][held] @ a.T / 121)**4 @ dual).argmax(1)
        print("holdout", key, sum(pred == labels[:n][held]))
        if key == "whole":
            sim = x[n:] @ x[:n].T / 121
            coef = polynomial(x[:n], labels[:n])
            print("valid nearest / polynomial", sum(labels[sim.argmax(1)] == labels[n:]),
                  sum((sim**4 @ coef).argmax(1) == labels[n:]))


def aggregation(images, labels, n):
    sift = cv.SIFT_create()
    grid = [cv.KeyPoint(x, y, d, 0) for d in (4, 8, 12)
            for y in range(8, 160, 8) for x in range(8, 160, 8)]
    patches = []
    for gray in images:
        _, desc = sift.compute(cv.resize(gray, (160, 160), interpolation=cv.INTER_AREA), grid)
        patches.append(np.sqrt(desc / np.maximum(1, desc.sum(1, keepdims=True))))
    centers = train.fit_vocabulary(patches[:n])
    counts = []
    for p in patches:
        ids = ((centers**2).sum(1) - (2*p) @ centers.T).argmin(1)
        counts.append(np.sqrt(np.bincount(ids, minlength=len(centers)) / len(p)).astype("f"))
    residuals = [rps.vlad(p, centers, np.ones(len(p), "f")) for p in patches]
    for key, x in (("words", np.stack(counts)), ("VLAD", np.stack(residuals))):
        weights = train.fit_ridge(x[:n], labels[:n])
        print("valid RootSIFT", key, sum((x[n:] @ weights).argmax(1) == labels[n:]))


def shifted(gray):
    h, w = gray.shape
    move = np.float32([[1, 0, round(w*.025)], [0, 1, round(h*.025)]])
    return cv.warpAffine(gray, move, (w, h), flags=cv.INTER_NEAREST, borderMode=cv.BORDER_REPLICATE)


def overlap(images, n, folds):
    # The distance between block averages bounds pixel MAE from below.
    small = [cv.resize(im, (320, 240), interpolation=cv.INTER_AREA) for im in images]
    means = np.stack([s.reshape(24, 10, 32, 10, 3).mean((1, 3)) for s in small])
    pairs = 0
    flagged = set()
    for i, image in enumerate(small):
        lower = np.abs(means[:min(i, n)] - means[i]).mean((1, 2, 3))
        for j in np.flatnonzero(lower < 4):
            if cv.absdiff(image, small[j]).mean() < 4:
                if i < n:
                    assert folds[i] == folds[j]
                    pairs += 1
                else:
                    flagged.add(i)
    print("similar train pairs / validation images", pairs, len(flagged))
    return flagged


def stability(images, labels, n, folds, extractor):
    # Preserve CSV order within each fold. Neither shifted nor held-out views enter fitting.
    pairs = [(extractor(g), extractor(cv.flip(g, 1))) for g in images[:n]]
    totals = np.zeros(2, int)
    for fold in (0, 1, 2, None):
        training = np.arange(n) if fold is None else np.flatnonzero(folds != fold)
        query = np.arange(n, len(images)) if fold is None else np.flatnonzero(folds == fold)
        patches = [p for i in training for p in pairs[i]]
        centers = train.fit_vocabulary(patches)
        pooling = {"equal scales": rps.equal_scale_weights()}
        if fold is None and extractor is hard_patches:
            pooling["uniform"] = np.ones(len(patches[0]), "f")
        for name, weights in pooling.items():
            x = np.stack([rps.vlad(p, centers, weights) for p in patches])
            coef = train.fit_ridge(x, np.repeat(labels[training], 2))
            hits = np.zeros(2, int)
            for i in query:
                for j, view in enumerate((images[i], shifted(images[i]))):
                    scores = rps.vlad(extractor(view), centers, weights) @ coef
                    hits[j] += scores.argmax() == labels[i]
            if fold is None:
                print(extractor.__name__, name, "valid original / shift", hits)
            else:
                totals += hits
    print(extractor.__name__, "held folds original / shift", totals)


if __name__ == "__main__":
    cv.setNumThreads(1)
    directory, rows = official_samples("rps", "train")
    valid_dir, valid = official_samples("rps", "valid")
    labels = np.array([int(r["class_id"]) for r in rows + valid])
    with (PROJECT_ROOT / "results/rps/folds.csv").open() as file:
        assignment = {r["filename"]: int(r["fold"]) for r in csv.DictReader(file)}
    folds = np.array([assignment[r["filename"]] for r in rows])
    color = [read_image(d / r["filename"]) for d, samples in [(directory, rows), (valid_dir, valid)]
             for r in samples]
    flagged = overlap(color, len(rows), folds)
    automatic_crop(color, rows + valid, len(rows))
    model = rps.RPSRecognizer()
    print("correct flagged", sum(model.predict(color[i]).label == rps.LABELS[labels[i]]
                                 for i in flagged))
    images = [cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in color]
    del color
    location(images, rows, labels, len(rows))
    aggregation(images, labels, len(rows))
    for extractor in (hard_patches, rps.multiscale_hog):
        stability(images, labels, len(rows), folds, extractor)
