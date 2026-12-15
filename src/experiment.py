"""Evaluate the effect of translation correction on a fixed SSIM detector."""
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import cv2
import numpy as np

from dataset import ROOT, pairs

RESULTS = ROOT / "results"
LEVELS = (0, 1, 2, 4, 8)
OFFSETS = [(0, 0)] + [(dx, dy) for d in LEVELS[1:] for dx, dy in
                      [(d, 0), (-d, 0), (0, d), (0, -d)]]
FEATURES = ("intensity", "gradient")
RADIUS = 16
MARGIN = 32
ROI = np.s_[MARGIN:-MARGIN, MARGIN:-MARGIN]
WINDOW = np.outer(np.hanning(1024), np.hanning(1024)).astype(np.float32)
cv2.setNumThreads(1)


def spectrum(image, feature):
    if feature == "gradient":
        gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
        image = cv2.magnitude(gx, gy)
    return cv2.dft((image - image.mean()) * WINDOW, flags=cv2.DFT_COMPLEX_OUTPUT)


def estimate(reference, moving):
    cross = cv2.mulSpectrums(moving, reference, 0, conjB=True)
    amplitude = cv2.magnitude(cross[:, :, 0], cross[:, :, 1])
    cross /= np.maximum(amplitude, 1e-8)[:, :, None]
    corr = cv2.idft(cross, flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)
    offsets = np.arange(-RADIUS, RADIUS + 1)
    local = corr[np.ix_(offsets, offsets)]
    row, col = np.unravel_index(local.argmax(), local.shape)
    peak = local[row, col]
    sides = (abs(offsets[:, None] - offsets[row]) > 2) | (abs(offsets - offsets[col]) > 2)
    background = local[sides]
    psr = (peak - background.mean()) / max(float(background.std()), 1e-8)
    return int(offsets[col]), int(offsets[row]), float(psr)


def shift(image, dx, dy):
    if dx == dy == 0:
        return image
    return cv2.warpAffine(image, np.float32([[1, 0, dx], [0, 1, dy]]),
                          (image.shape[1], image.shape[0]), flags=cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_REFLECT_101)


def smooth(image):
    return cv2.GaussianBlur(image, (11, 11), 1.5)


def distance(first, second):
    a, b = smooth(first), smooth(second)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    luminance = (2 * a * b + c1) / (a * a + b * b + c1)
    variance = smooth(first * first) - a * a + smooth(second * second) - b * b
    contrast = (2 * (smooth(first * second) - a * b) + c2) / (variance + c2)
    return (1 - luminance * contrast)[ROI].copy()


def f1(tp, fp, fn):
    return 2 * tp / max(1, 2 * tp + fp + fn)


def fit_detector():
    # Histogram bins implement score >= threshold, including equality.
    grid = np.arange(1, 201, dtype=np.float32) / 100
    hist = np.zeros((2, len(grid) + 1), dtype=np.int64)
    for _, first, second, mask in pairs("val"):
        bins = np.searchsorted(grid, distance(first, second), side="right")
        labels = mask[ROI]
        for value in (0, 1):
            hist[value] += np.bincount(bins[labels == value], minlength=len(grid) + 1)
    fp, tp = hist[:, ::-1].cumsum(axis=1)[:, -2::-1]
    scores = 2 * tp / (hist[1].sum() + tp + fp)
    return round(float(grid[scores.argmax()]), 2)


def evaluate_pair(pair, threshold):
    name, first, second, mask = pair
    truth = mask[ROI]
    positives = int(truth.sum())
    refs = {feature: spectrum(first, feature) for feature in FEATURES}

    @lru_cache(maxsize=None)
    def counts(dx, dy):
        # The 32 px margin covers 8 px shift + 16 px correction + 5 px SSIM radius.
        predicted = distance(first, shift(second, dx, dy)) >= np.float32(threshold)
        tp = int(np.count_nonzero(predicted & truth))
        return tp, int(predicted.sum()) - tp, positives - tp

    rows = []
    for dx, dy in OFFSETS:
        shifted = shift(second, dx, dy)
        raw = counts(dx, dy)
        for feature in FEATURES:
            sx, sy, psr = estimate(refs[feature], spectrum(shifted, feature))
            corrected = counts(dx - sx, dy - sy)
            rows.append(dict(scene=name, level=abs(dx) + abs(dy), dx=dx, dy=dy,
                             feature=feature, sx=sx, sy=sy, psr=psr,
                             tp=raw[0], fp=raw[1], fn=raw[2],
                             adj_tp=corrected[0], adj_fp=corrected[1], adj_fn=corrected[2]))
    return rows


def write_csv(name, rows):
    path = RESULTS / name
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def evaluate(split, threshold):
    rows = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, batch in enumerate(pool.map(lambda p: evaluate_pair(p, threshold), pairs(split)), 1):
            rows.extend(batch)
            if i % 16 == 0:
                print(split, i, flush=True)
    write_csv(f"{split}.csv", rows)
    return rows


def counts_for(row, gate):
    prefix = "adj_" if row["psr"] >= gate else ""
    return tuple(row[prefix + key] for key in ("tp", "fp", "fn"))


def fit_gates(rows):
    sweep = []
    gates = {}
    for feature in FEATURES:
        groups = [[row for row in rows if row["feature"] == feature and row["level"] == level]
                  for level in LEVELS]
        candidates = [0, *range(3, 31), 40, 50, 75, 100, 1000]
        scores = []
        for gate in candidates:
            means = []
            for group in groups:
                totals = np.sum([counts_for(row, gate) for row in group], axis=0)
                means.append(f1(*totals))
            scores.append(float(np.mean(means)))
            sweep.append(dict(feature=feature, gate=gate, mean_f1=scores[-1]))
        gates[feature] = candidates[int(np.argmax(scores))]
    write_csv("validation_grid.csv", sweep)
    return gates


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    threshold = fit_detector()
    print("SSIM distance threshold", threshold, flush=True)
    gates = fit_gates(evaluate("val", threshold))
    config = {"threshold": threshold, "gates": gates}
    print(config, flush=True)
    (RESULTS / "parameters.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    evaluate("test", threshold)
