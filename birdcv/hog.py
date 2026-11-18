"""Multiscale HOG sliding windows with a linear SVM and hard-negative mining."""

import argparse
from functools import lru_cache
import json
import time
from pathlib import Path

import cv2
import numpy as np
from sklearn.svm import LinearSVC
import torch
from torchvision.ops import nms

from .data import box_iou, read_rgb, read_split

CELL = 4
BINS = 9
WINDOW = 24
# A 24px window has 5x5 blocks, each with 4 cells and 9 bins: 900 descriptor values.
BLOCKS = WINDOW // CELL - 1
RATIOS = (0.63, 1.0, 1.59, 2.52)
SIZES = tuple(12 * 1.43 ** i for i in range(11)) + (480.0,)
GEOMETRIES = tuple((round(s * r**0.5), round(s / r**0.5)) for s in SIZES for r in RATIOS)


@lru_cache(maxsize=16)
def cell_indices(rows, cols):
    y = np.arange(rows, dtype=np.int32)[:, None] // CELL
    x = np.arange(cols, dtype=np.int32)[None, :] // CELL
    return ((y * (cols // CELL) + x) * BINS).ravel()


def block_map(gray):
    """Vote into unsigned orientation bins and apply overlapping L2-Hys."""
    rows, cols = gray.shape
    gray = gray[:rows // CELL * CELL, :cols // CELL * CELL].astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=1)
    mag, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    phase = (angle.ravel() % 180) * (BINS / 180)
    lower = phase.astype(np.int32)
    weight = phase - lower
    base = cell_indices(*gray.shape)
    hist = np.bincount(base + lower % BINS, mag.ravel() * (1 - weight), minlength=base[-1] + BINS)
    hist += np.bincount(base + (lower + 1) % BINS, mag.ravel() * weight, minlength=len(hist))
    hist = hist.astype(np.float32).reshape(gray.shape[0] // CELL, gray.shape[1] // CELL, BINS)
    blocks = np.concatenate((hist[:-1, :-1], hist[:-1, 1:], hist[1:, :-1], hist[1:, 1:]), axis=2)
    blocks /= np.sqrt((blocks**2).sum(axis=2, keepdims=True) + 1e-6)
    np.minimum(blocks, 0.2, out=blocks)
    blocks /= np.sqrt((blocks**2).sum(axis=2, keepdims=True) + 1e-6)
    return blocks


def crop_feature(gray, box):
    x1, y1, x2, y2 = np.rint(box).astype(int)
    patch = gray[y1:max(y1 + 1, y2), x1:max(x1 + 1, x2)]
    return block_map(cv2.resize(patch, (WINDOW, WINDOW), interpolation=cv2.INTER_LINEAR)).ravel()


def best_indices(scores, limit):
    if len(scores) > limit:
        indices = np.argpartition(scores, -limit)[-limit:]
    else:
        indices = np.arange(len(scores))
    return indices[np.argsort(-scores[indices], kind="stable")]


class HOGDetector:
    def __init__(self, weights, bias):
        self.weights = np.asarray(weights, dtype=np.float32).reshape(BLOCKS, BLOCKS, -1)
        self.bias = float(bias)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as checkpoint:
            return cls(checkpoint["weights"], checkpoint["bias"].item())

    # Correlate SVM weights with shared feature maps instead of recomputing HOG for every window.
    def candidates(self, gray, features=False):
        boxes, scores, descriptors = [], [], []
        height, width = gray.shape
        for win_w, win_h in GEOMETRIES:
            if win_w > width or win_h > height:
                continue
            cols, rows = round(width * WINDOW / win_w), round(height * WINDOW / win_h)
            level = cv2.resize(gray, (cols, rows), interpolation=cv2.INTER_LINEAR)
            blocks = block_map(level)
            grid = cv2.matchTemplate(blocks, self.weights, cv2.TM_CCORR)
            picks = best_indices(grid.ravel(), 100)
            ys, xs = np.unravel_index(picks, grid.shape)
            coordinates = np.column_stack((xs * CELL, ys * CELL, xs * CELL + WINDOW, ys * CELL + WINDOW))
            # Map the warped pyramid-level window coordinates back to the original image.
            boxes.append(coordinates * [width / cols, height / rows, width / cols, height / rows])
            scores.append(grid.ravel()[picks] + self.bias)
            if features:
                descriptors.extend(blocks[y:y+BLOCKS, x:x+BLOCKS].ravel() for y, x in zip(ys, xs))
        if not scores:
            return np.empty((0, 4), dtype=np.float32), np.empty(0, dtype=np.float32), None
        return (
            np.concatenate(boxes).astype(np.float32),
            np.concatenate(scores),
            np.stack(descriptors) if features else None,
        )

    def __call__(self, image):
        boxes, scores, _ = self.candidates(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY))
        order = best_indices(scores, 2200)
        boxes, scores = boxes[order], scores[order]
        keep = nms(torch.from_numpy(boxes), torch.from_numpy(scores), 0.40)[:300].numpy()
        return boxes[keep], scores[keep]


def fit(samples, seed, hard_images):
    rng = np.random.default_rng(seed)
    features, labels = [], []
    geometries = np.asarray(GEOMETRIES)
    for index, sample in enumerate(samples, 1):
        gray = cv2.cvtColor(read_rgb(sample.path), cv2.COLOR_RGB2GRAY)
        for box in sample.boxes:
            features.append(crop_feature(gray, box))
            labels.append(1)
        shapes = geometries[(geometries <= [sample.width, sample.height]).all(axis=1)]
        sizes = shapes[rng.integers(len(shapes), size=48)]
        origins = (rng.random((len(sizes), 2)) * ([sample.width, sample.height] - sizes + 1)).astype(int)
        proposals = np.column_stack((origins, origins + sizes))
        overlap = box_iou(proposals, sample.boxes).max(axis=1, initial=0)
        # Low-IoU negatives may still contain a poorly localized bird; they are not all bird-free crops.
        for box in proposals[overlap < 0.10][:6]:
            features.append(crop_feature(gray, box))
            labels.append(0)
        if index % 200 == 0:
            print(f"Initial training features: {index}/{len(samples)}", flush=True)

    def train_svm():
        classifier = LinearSVC(C=0.03, class_weight="balanced", dual=False, max_iter=2000, random_state=seed)
        classifier.fit(np.asarray(features, dtype=np.float32), labels)
        return HOGDetector(classifier.coef_[0], classifier.intercept_[0])

    detector = train_svm()
    initial = len(labels)
    # Mine a fixed-seed subset of training images; validation/test images are excluded.
    mine = rng.choice(len(samples), size=min(hard_images, len(samples)), replace=False)
    for index, sample_id in enumerate(mine, 1):
        sample = samples[sample_id]
        gray = cv2.cvtColor(read_rgb(sample.path), cv2.COLOR_RGB2GRAY)
        boxes, margins, descriptors = detector.candidates(gray, features=True)
        overlap = box_iou(boxes, sample.boxes).max(axis=1, initial=0)
        valid = np.flatnonzero((overlap < 0.15) & (margins > -0.5))
        ranked = valid[best_indices(margins[valid], 64)]
        if len(ranked):
            keep = nms(torch.from_numpy(boxes[ranked]), torch.from_numpy(margins[ranked]), 0.30)[:8].numpy()
            features.extend(descriptors[ranked[keep]])
            labels.extend([0] * len(keep))
        if index % 50 == 0:
            print(f"Hard-negative mining: {index}/{len(mine)}", flush=True)
    added = len(labels) - initial
    if added:
        detector = train_svm()
    return detector, {"positive_windows": sum(labels), "negative_windows": len(labels) - sum(labels),
                      "hard_negatives": added, "mining_images": len(mine)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hard-images", type=int, default=250)
    parser.add_argument("--seed", type=int, default=9517)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    samples = read_split(args.data, "train")
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    detector, info = fit(samples, args.seed, args.hard_images)
    info.update(seconds=time.perf_counter() - start, train_images=len(samples), seed=args.seed, device="cpu")
    np.savez(args.output / "model.npz", weights=detector.weights, bias=detector.bias)
    (args.output / "training.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
