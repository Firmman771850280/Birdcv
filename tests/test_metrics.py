"""Boundary cases for the shared matching and metrics."""

from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
from birdcv.metrics import average_precision, calibrate, match_frame, operating_points
from experiment import metric_rows, perturb


def boxes(*rows):
    return np.array(rows, dtype=np.float32).reshape(-1, 4)


def sample(name, truth):
    return SimpleNamespace(path=Path(name), width=512, height=512, boxes=truth)


class MetricChecks(unittest.TestCase):
    def test_threshold_and_duplicate(self):
        truth = boxes([0, 0, 10, 10])
        pred = boxes([0, 0, 5, 10], [0, 0, 10, 10])
        scores = np.array([0.9, 0.8])
        np.testing.assert_array_equal(match_frame(pred, scores, truth, 0.5), [0, -1])
        np.testing.assert_array_equal(match_frame(pred, scores, truth, 0.75), [-1, 0])

    def test_best_unmatched_ground_truth(self):
        np.testing.assert_array_equal(
            match_frame(
                boxes([0, 0, 10, 10], [0, 0, 10, 10]),
                np.array([0.9, 0.8]),
                boxes([0, 0, 10, 10], [2, 0, 12, 10]),
            ),
            [0, 1],
        )

    def test_global_order_and_unreachable_recall(self):
        ap, _, _ = average_precision(
            [(boxes([0, 0, 10, 10]), np.array([0.8])), (boxes([0, 0, 10, 10]), np.array([0.9]))],
            [boxes([0, 0, 10, 10], [25, 25, 35, 35]), boxes()],
        )
        self.assertAlmostEqual(ap, 0.5 * 51 / 101)

    def test_empty_inputs(self):
        pred = [(boxes(), np.empty(0))]
        self.assertEqual(average_precision(pred, [boxes([0, 0, 10, 10])])[0], 0)
        self.assertIsNone(average_precision(pred, [boxes()])[0])
        self.assertEqual(calibrate(pred, [boxes([0, 0, 10, 10])]), float('inf'))

    def test_score_tie_group(self):
        truth = boxes([0, 0, 10, 10])
        p = (boxes([0, 0, 10, 10], [20, 20, 30, 30]), np.array([0.8, 0.8]))
        threshold = calibrate([p], [truth])
        self.assertEqual(threshold, 0.8)
        row = operating_points([p], [sample('a.jpg', truth)], threshold)[0]
        self.assertEqual((row['tp'], row['fp'], row['fn']), (1, 1, 0))

    def test_count_absolute_errors_and_small_area(self):
        truth = boxes([0, 0, 31, 31], [100, 100, 132, 132])
        samples = [sample('a.jpg', truth), sample('b.jpg', boxes())]
        rows, _, _ = metric_rows(
            {
                'test': [
                    (boxes([0, 0, 31, 31]), np.array([0.8])),
                    (boxes([10, 10, 20, 20]), np.array([0.8])),
                ]
            },
            samples,
            {'test': 0.8},
            'clean',
        )
        row = rows[0]
        self.assertEqual(row['count_mae'], 1)
        self.assertEqual(row['small_gt'], 1)
        self.assertEqual(row['small_recall'], 1)
        self.assertEqual(row['empty_false_alarm_rate'], 1)

    def test_repeatable_noise(self):
        image = np.full((19, 19, 3), 160, np.uint8)
        strong = perturb(image, 'low_light_strong', 'a.jpg')
        np.testing.assert_array_equal(strong, perturb(image, 'low_light_strong', 'a.jpg'))
        self.assertEqual(strong.shape, image.shape)
        self.assertLess(strong.mean(), perturb(image, 'low_light_mild', 'a.jpg').mean())
        self.assertFalse(np.array_equal(strong, perturb(image, 'low_light_strong', 'b.jpg')))


if __name__ == '__main__':
    unittest.main()
