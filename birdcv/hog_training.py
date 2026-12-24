"""Train HOG–SVM on the same window grid used at inference."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
import time

import cv2
import numpy as np
from sklearn.svm import LinearSVC

from .data import read_rgb, box_iou
from .hog import (
    CELL,
    WINDOW,
    BLOCKS,
    GEOMETRIES,
    HOGDetector,
    attenuate,
    best_indices,
    closest_anchors,
    level_features,
    level_layout,
    project_boxes,
    suppress,
)

UNWEIGHTED = "Aligned HOG, no contrast weighting"
UNMINED = "Aligned HOG, no hard-negative mining"
MINED = "Aligned HOG, two mining rounds"


def background_mask(boxes, truth):
    # A large window can swallow a labeled bird while having very low IoU.
    # Exclude such windows from the background labels.
    valid = box_iou(boxes, truth).max(axis=1, initial=0) < 0.15
    overlap = np.maximum(
        np.minimum(boxes[:, None, 2:], truth[None, :, 2:])
        - np.maximum(boxes[:, None, :2], truth[None, :, :2]),
        0,
    ).prod(axis=2)
    truth_area = np.maximum((truth[:, 2:] - truth[:, :2]).prod(axis=1), 1e-8)
    return valid & ((overlap / truth_area).max(axis=1, initial=0) < 0.35)


def initial_windows(task, contrast_floor):
    """Sample training windows and return both descriptor variants with shared labels."""
    sample, seed = task
    rng = np.random.default_rng(seed)
    gray = cv2.cvtColor(read_rgb(sample.path), cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    geometries = [g for g in GEOMETRIES if g[0] <= w and g[1] <= h]
    assigned = {}
    if len(sample.boxes):
        ious, positions = closest_anchors(gray.shape, sample.boxes, geometries)
        for index, column in enumerate(ious.T):
            for level in best_indices(column, 3):
                if column[level] >= 0.5:
                    y, x = positions[level]
                    assigned.setdefault(level, {})[(y[index], x[index])] = 1
    # Sample random, low-overlap windows from a few grid levels on each image.
    for level in rng.choice(len(geometries), min(len(geometries), 4), replace=False):
        geometry = geometries[level]
        cols, rows = level_layout(gray.shape, geometry)
        xs = rng.integers((cols - WINDOW) // CELL + 1, size=32)
        ys = rng.integers((rows - WINDOW) // CELL + 1, size=32)
        valid = background_mask(project_boxes(gray.shape, geometry, ys, xs), sample.boxes)
        picks = assigned.setdefault(level, {})
        for y, x in list(dict.fromkeys(zip(ys[valid], xs[valid])))[:3]:
            picks.setdefault((y, x), 0)

    labels, raw, weighted = [], [], []
    for level, windows in assigned.items():
        if not windows:
            continue
        block, energy = level_features(gray, geometries[level])
        for (y, x), label in windows.items():
            grid = block[y : y + BLOCKS, x : x + BLOCKS]
            raw.append(grid.ravel())
            weighted.append(
                attenuate(grid, energy[y : y + BLOCKS, x : x + BLOCKS], contrast_floor).ravel()
            )
            labels.append(label)
    return (
        np.asarray(raw, dtype=np.float32),
        np.asarray(weighted, dtype=np.float32),
        np.asarray(labels, dtype=np.int8),
    )


def mine_image(sample, model):
    """Collect high-scoring background windows mistaken for birds by the current SVM."""
    gray = cv2.cvtColor(read_rgb(sample.path), cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    candidates = []
    for geometry in GEOMETRIES:
        if geometry[0] > w or geometry[1] > h:
            continue
        blocks, energy = level_features(gray, geometry)
        blocks = attenuate(blocks, energy, model.contrast_floor)
        scores = model.score_grid(blocks)
        picks = best_indices(scores.ravel(), 50)
        ys, xs = np.unravel_index(picks, scores.shape)
        boxes = project_boxes(gray.shape, geometry, ys, xs)
        margins = scores.ravel()[picks]
        valid = np.flatnonzero((margins > 0) & background_mask(boxes, sample.boxes))[:8]
        if len(valid):
            descriptors = [
                blocks[y : y + BLOCKS, x : x + BLOCKS].ravel() for y, x in zip(ys[valid], xs[valid])
            ]
            candidates.append((boxes[valid], margins[valid], np.stack(descriptors)))
    if not candidates:
        return np.empty((0, model.weights.size), np.float32)
    boxes, margins, descriptors = (np.concatenate(part) for part in zip(*candidates))
    # Avoid spending the round on nearly duplicate responses to the same texture.
    return descriptors[suppress(boxes, margins, 0.30, 12)]


def fit_linear(features, labels, seed, contrast_floor):
    """Fit the same class-balanced linear SVM for each control variant."""
    classifier = LinearSVC(
        C=0.03, class_weight="balanced", dual=False, max_iter=2000, random_state=seed
    )
    classifier.fit(features, labels)
    return HOGDetector(classifier.coef_[0], classifier.intercept_[0], contrast_floor)


def fit_variants(samples, *, seed, hard_images, mining_rounds, contrast_floor, workers=2):
    """Fit the ablation arms from the same sampled patches and original split."""
    started = time.perf_counter()
    rows = []
    rng = np.random.default_rng(seed)
    tasks = zip(samples, rng.integers(0, 2**32, len(samples)), strict=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, row in enumerate(
            pool.map(partial(initial_windows, contrast_floor=contrast_floor), tasks), 1
        ):
            if len(row[2]):
                rows.append(row)
            if i % 200 == 0 or i == len(samples):
                print(f"Aligned HOG patches: {i}/{len(samples)}", flush=True)
        raw, features, labels = (np.concatenate(parts) for parts in zip(*rows))
        del rows
        unweighted = fit_linear(raw, labels, seed, 0.0)
        del raw
        unmined = fit_linear(features, labels, seed, contrast_floor)
        selected = unmined
        initial_seconds = time.perf_counter() - started
        added = []
        order = rng.permutation(len(samples))
        for round_index in range(mining_rounds):
            # Use different images in successive rounds whenever the split is large enough.
            indices = np.take(
                order,
                np.arange(round_index * hard_images, (round_index + 1) * hard_images),
                mode="wrap",
            )
            chunks = []
            for i, mined in enumerate(
                pool.map(partial(mine_image, model=selected), (samples[j] for j in indices)), 1
            ):
                if len(mined):
                    chunks.append(mined)
                if i % 80 == 0 or i == len(indices):
                    print(
                        f"HOG mining round {round_index + 1}: {i}/{len(indices)} images", flush=True
                    )
            count = sum(map(len, chunks))
            added.append(count)
            if count:
                features = np.concatenate([features, *chunks])
                labels = np.concatenate([labels, np.zeros(count, dtype=np.int8)])
                selected = fit_linear(features, labels, seed, contrast_floor)

    return {UNWEIGHTED: unweighted, UNMINED: unmined, MINED: selected}, {
        "seconds": time.perf_counter() - started,
        "initial_fit_seconds": initial_seconds,
        "positive_windows": int(labels.sum()),
        "initial_background_windows": int(len(labels) - labels.sum() - sum(added)),
        "hard_negatives_per_round": added,
        "hard_images_per_round": hard_images,
        "workers": workers,
        "contrast_floor": contrast_floor,
        "train_images": len(samples),
        "seed": seed,
        "mining_margin": 0.0,
        "initial_fit_scope": "Includes the unweighted control and the contrast-weighted fit.",
    }
