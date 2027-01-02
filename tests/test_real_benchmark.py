import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.measurements import measure_particles
from src.real_benchmark import (
    detection_metrics, evaluate_instances, infer_polarity,
    maximum_matching, read_reference
)


def rectangle(x, y, width, height):
    return np.array([
        [[x, y]], [[x + width - 1, y]],
        [[x + width - 1, y + height - 1]], [[x, y + height - 1]]
    ], dtype=np.int32)


class RealBenchmarkTests(unittest.TestCase):
    def test_exact_instance_match(self):
        labels = np.zeros((100, 100), dtype=np.uint16)
        labels[10:30, 10:30] = 11
        labels[60:80, 60:80] = 420
        contours = [rectangle(10, 10, 20, 20), rectangle(60, 60, 20, 20)]
        measured = measure_particles(contours, labels.shape)
        result, matches = evaluate_instances(contours, measured, labels)
        self.assertEqual(result["tp"], 2)
        self.assertEqual(result["fp"], 0)
        self.assertEqual(result["fn"], 0)
        self.assertEqual(result["f1_pct"], 100)
        self.assertEqual(result["mean_matched_iou"], 1)
        self.assertEqual({m["reference_id"] for m in matches}, {11, 420})

    def test_false_positive_and_missed_particle(self):
        labels = np.zeros((100, 100), dtype=np.uint16)
        labels[10:30, 10:30] = 1
        labels[60:80, 60:80] = 2
        contours = [rectangle(10, 10, 20, 20), rectangle(45, 10, 20, 20)]
        result, _ = evaluate_instances(
            contours, measure_particles(contours, labels.shape), labels
        )
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 1, 1))
        self.assertEqual(result["f1_pct"], 50)

    def test_merged_prediction_can_match_at_most_one_reference(self):
        labels = np.zeros((60, 60), dtype=np.uint16)
        labels[10:30, 10:20] = 1
        labels[10:30, 20:30] = 2
        contours = [rectangle(10, 10, 20, 20)]
        result, matches = evaluate_instances(
            contours, measure_particles(contours, labels.shape), labels
        )
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 0, 1))
        self.assertAlmostEqual(matches[0]["iou"], 0.5)

    def test_reassignment_finds_maximum_one_to_one_matching(self):
        matches = maximum_matching({
            0: [(10, 0.9), (20, 0.6)],
            1: [(10, 0.8)]
        })
        self.assertEqual({(p, t) for p, t, _ in matches}, {(0, 20), (1, 10)})

    def test_empty_results(self):
        labels = np.zeros((60, 60), dtype=np.uint16)
        labels[10:30, 10:30] = 1
        result, matches = evaluate_instances([], [], labels)
        self.assertEqual(matches, [])
        self.assertEqual(result["fn"], 1)
        self.assertIsNone(result["precision_pct"])
        self.assertEqual(result["recall_pct"], 0)
        self.assertEqual(result["f1_pct"], 0)
        self.assertIsNone(detection_metrics(0, 0, 0)["f1_pct"])

    def test_polarity_without_using_reference(self):
        image = np.full((100, 100, 3), 230, dtype=np.uint8)
        cv2.circle(image, (50, 50), 15, (30, 30, 30), -1)
        self.assertEqual(infer_polarity(image)[0], "dark")
        self.assertEqual(infer_polarity(255 - image)[0], "light")

    def test_reference_retains_integer_ids(self):
        labels = np.array([[0, 260], [12, 1200]], dtype=np.uint16)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.png"
            Image.fromarray(labels).save(path)
            loaded = read_reference(path)
        self.assertTrue(np.array_equal(loaded, labels))


if __name__ == "__main__":
    unittest.main()
