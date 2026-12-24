"""Dense HOG window descriptors and a multiscale linear SVM detector."""

from functools import lru_cache

import cv2
import numpy as np
import torch
from torchvision.ops import nms

from .data import box_iou

CELL = 4
BINS = 9
WINDOW = 24
BLOCKS = WINDOW // CELL - 1
RATIOS = (0.63, 1.0, 1.59, 2.52)
SIZES = tuple(12 * 1.43**i for i in range(11)) + (480.0,)
GEOMETRIES = tuple((round(s * r**0.5), round(s / r**0.5)) for s in SIZES for r in RATIOS)
EMPTY_BOXES = np.empty((0, 4), np.float32)
EMPTY_SCORES = np.empty(0, np.float32)


@lru_cache(maxsize=8)
def cell_indices(rows, cols):
    row = np.arange(rows, dtype=np.int32)[:, None] // CELL
    col = np.arange(cols, dtype=np.int32)[None, :] // CELL
    return ((row * (cols // CELL) + col) * BINS).ravel()


def block_map(gray):
    """Compute neighboring-cell L2-Hys blocks and retain their pre-normalization energy."""
    height, width = gray.shape
    gray = gray[: height // CELL * CELL, : width // CELL * CELL].astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=1)
    mag, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    phase = (angle.ravel() % 180) * (BINS / 180)
    lower = phase.astype(np.int32)
    fraction = phase - lower
    base = cell_indices(*gray.shape)
    hist = np.bincount(base + lower % BINS, mag.ravel() * (1 - fraction), minlength=base[-1] + BINS)
    hist += np.bincount(base + (lower + 1) % BINS, mag.ravel() * fraction, minlength=len(hist))
    hist = hist.astype(np.float32).reshape(gray.shape[0] // CELL, gray.shape[1] // CELL, BINS)
    blocks = np.concatenate((hist[:-1, :-1], hist[:-1, 1:], hist[1:, :-1], hist[1:, 1:]), axis=2)
    energy = np.linalg.norm(blocks, axis=2, keepdims=True)
    blocks /= np.sqrt(energy**2 + 1e-6)
    np.minimum(blocks, 0.2, out=blocks)
    blocks /= np.sqrt((blocks**2).sum(axis=2, keepdims=True) + 1e-6)
    return blocks, energy


def attenuate(blocks, energy, floor):
    # Apply contrast weighting after L2-Hys so its second normalization cannot undo it.
    return blocks * np.minimum(energy / floor, 1) if floor > 0 else blocks


def level_layout(shape, geometry):
    """Scale the image so the requested window fits the fixed HOG descriptor."""
    h, w = shape
    win_w, win_h = geometry
    return round(w * WINDOW / win_w), round(h * WINDOW / win_h)


def level_features(gray, geometry):
    cols, rows = level_layout(gray.shape, geometry)
    return block_map(cv2.resize(gray, (cols, rows), interpolation=cv2.INTER_LINEAR))


def project_boxes(shape, geometry, ys, xs):
    """Map HOG grid positions back to corner coordinates in the original image."""
    h, w = shape
    cols, rows = level_layout(shape, geometry)
    x, y = np.asarray(xs) * CELL, np.asarray(ys) * CELL
    return (
        np.column_stack((x, y, x + WINDOW, y + WINDOW)) * [w / cols, h / rows, w / cols, h / rows]
    ).astype(np.float32)


def closest_anchors(shape, truth, geometries):
    """Best-centered allowed anchor for every box and geometry, including edge clipping."""
    h, w = shape
    center = (truth[:, :2] + truth[:, 2:]) / 2
    truth_area = (truth[:, 2:] - truth[:, :2]).prod(axis=1)
    overlaps, positions = [], []
    for geometry in geometries:
        cols, rows = level_layout(shape, geometry)
        x = np.clip(
            np.rint((center[:, 0] * cols / w - WINDOW / 2) / CELL), 0, (cols - WINDOW) // CELL
        )
        y = np.clip(
            np.rint((center[:, 1] * rows / h - WINDOW / 2) / CELL), 0, (rows - WINDOW) // CELL
        )
        x, y = x.astype(int), y.astype(int)
        boxes = project_boxes(shape, geometry, y, x)
        wh = np.maximum(
            np.minimum(boxes[:, 2:], truth[:, 2:]) - np.maximum(boxes[:, :2], truth[:, :2]), 0
        )
        inter = wh.prod(axis=1)
        overlaps.append(inter / (truth_area + (boxes[:, 2:] - boxes[:, :2]).prod(axis=1) - inter))
        positions.append((y, x))
    return np.array(overlaps), positions


def best_indices(scores, limit):
    selected = (
        np.argpartition(scores, -limit)[-limit:] if len(scores) > limit else np.arange(len(scores))
    )
    return selected[np.argsort(-scores[selected], kind="stable")]


def suppress(boxes, scores, iou, limit):
    if not len(scores):
        return np.empty(0, dtype=int)
    return nms(torch.from_numpy(boxes), torch.from_numpy(scores), iou)[:limit].numpy()


class HOGDetector:
    """Score multiscale HOG windows with a trained linear SVM."""

    def __init__(self, weights, bias, contrast_floor=0.0, nms_iou=0.40, max_detections=300):
        self.weights = np.asarray(weights, dtype=np.float32).reshape(BLOCKS, BLOCKS, -1)
        self.bias = float(bias)
        self.contrast_floor = float(contrast_floor)
        self.nms_iou = float(nms_iou)
        self.max_detections = int(max_detections)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as checkpoint:
            floor = float(checkpoint["contrast_floor"]) if "contrast_floor" in checkpoint else 0.0
            return cls(
                checkpoint["weights"],
                checkpoint["bias"],
                floor,
                float(checkpoint.get("nms_iou", 0.4)),
                int(checkpoint.get("max_detections", 300)),
            )

    def save(self, path):
        np.savez(
            path,
            weights=self.weights,
            bias=self.bias,
            contrast_floor=self.contrast_floor,
            nms_iou=self.nms_iou,
            max_detections=self.max_detections,
        )

    def score_grid(self, blocks):
        """Return the SVM margin at each top-left window position."""
        return cv2.matchTemplate(blocks, self.weights, cv2.TM_CCORR) + self.bias

    def __call__(self, image):
        return scan(image, [self])[0][0]


def scan(image, models, truth=None, postprocessing=None):
    """Share dense feature maps across an ablation. Optionally audit proposal coverage."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    geometries = [g for g in GEOMETRIES if g[0] <= w and g[1] <= h]
    candidates = {model: [] for model in models}
    score_audit = []
    for geometry in geometries:
        block, energy = level_features(gray, geometry)
        # Ablation variants reuse each block map and each contrast weighting.
        by_floor = {
            floor: attenuate(block, energy, floor) for floor in {m.contrast_floor for m in models}
        }
        for model, records in candidates.items():
            features = by_floor[model.contrast_floor]
            scores = model.score_grid(features)
            picks = best_indices(scores.ravel(), 100)
            ys, xs = np.unravel_index(picks, scores.shape)
            records.append((project_boxes(gray.shape, geometry, ys, xs), scores.ravel()[picks]))
            if truth is not None and not score_audit:
                yi, xi = len(scores) // 2, scores.shape[1] // 2
                direct = (
                    np.sum(features[yi : yi + BLOCKS, xi : xi + BLOCKS] * model.weights)
                    + model.bias
                )
                score_audit.append(float(abs(scores[yi, xi] - direct)))
    predictions, audits = [], []
    merged = {
        model: (
            tuple(np.concatenate(part) for part in zip(*records))
            if records
            else (EMPTY_BOXES, EMPTY_SCORES)
        )
        for model, records in candidates.items()
    }
    if postprocessing is None:
        postprocessing = [(model, model.nms_iou, model.max_detections) for model in models]
    for model, iou, cap in postprocessing:
        boxes, scores = merged[model]
        order = best_indices(scores, 2200)
        keep = order[suppress(boxes[order], scores[order], iou, cap)]
        predictions.append((boxes[keep], scores[keep]))
        if truth is not None:
            # This is many-to-one proposal coverage, so it is an upper bound on recall.
            hits = lambda b: int((box_iou(b, truth).max(axis=0, initial=0) >= 0.5).sum())
            audits.append(
                {
                    "gt": len(truth),
                    "per_scale_top100": hits(boxes),
                    "global_top2200": hits(boxes[order]),
                    "post_nms_limit": hits(boxes[keep]),
                }
            )
    if truth is not None and geometries:
        overlap, _ = closest_anchors(gray.shape, truth, geometries)
        for audit in audits:
            audit["all_anchors"] = int((overlap.max(axis=0, initial=0) >= 0.5).sum())
            audit["template_score_error"] = max(score_audit, default=0.0)
    return predictions, audits
