"""Geometry, scorer and contrast-gate checks for the aligned detector."""

import unittest

import numpy as np

from birdcv.data import box_iou
from birdcv.hog import (
    BLOCKS,
    CELL,
    WINDOW,
    HOGDetector,
    attenuate,
    block_map,
    closest_anchors,
    level_layout,
    project_boxes,
)
from birdcv.hog_training import background_mask


class HOGChecks(unittest.TestCase):
    def test_dense_score_matches_explicit_window(self):
        rng = np.random.default_rng(1)
        gray = rng.integers(0, 256, size=(45, 59), dtype=np.uint8)
        blocks, energy = block_map(gray)
        features = attenuate(blocks, energy, 80)
        model = HOGDetector(rng.normal(size=900), 0.125, 80)
        grid = model.score_grid(features)
        for y, x in [(0, 0), (2, 3), (grid.shape[0] - 1, grid.shape[1] - 1)]:
            expected = np.sum(features[y : y + BLOCKS, x : x + BLOCKS] * model.weights) + model.bias
            self.assertAlmostEqual(float(grid[y, x]), expected, places=4)

    def test_weak_blocks_stay_attenuated_after_l2_hys(self):
        rng = np.random.default_rng(4)
        gray = 128 + rng.integers(0, 2, size=(24, 24), dtype=np.uint8)
        blocks, energy = block_map(gray)
        self.assertGreater(float(np.linalg.norm(blocks)), 4.9)
        self.assertLess(float(np.linalg.norm(attenuate(blocks, energy, 80))), 2.5)

    def test_best_anchor_matches_exhaustive_search(self):
        shape = (37, 49)
        truth = np.array([[0, 3, 12.5, 13], [27, 14, 48.9, 32]], np.float32)
        geometries = [(11, 19), (24, 24)]
        nearest, _ = closest_anchors(shape, truth, geometries)
        for geometry, overlap in zip(geometries, nearest, strict=True):
            width, height = level_layout(shape, geometry)
            y, x = np.indices(((height - WINDOW) // CELL + 1, (width - WINDOW) // CELL + 1))
            grid = project_boxes(shape, geometry, y.ravel(), x.ravel())
            np.testing.assert_allclose(box_iou(grid, truth).max(axis=0), overlap)

    def test_large_low_iou_box_cannot_be_background_if_it_contains_a_bird(self):
        truth = np.array([[9, 9, 12, 12]], np.float32)
        windows = np.array([[0, 0, 30, 30], [14, 14, 30, 30]], np.float32)
        np.testing.assert_array_equal(background_mask(windows, truth), [False, True])


if __name__ == "__main__":
    unittest.main()
