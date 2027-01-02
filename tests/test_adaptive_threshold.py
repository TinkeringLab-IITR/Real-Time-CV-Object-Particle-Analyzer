import unittest

import cv2
import numpy as np

from src.measurements import measure_particles
from src.reliability_lab import (
    build_cases, create_low_contrast_case, evaluate_measurements
)
from src.segmentation import preprocess_image, segment_particles


class AdaptiveThresholdTests(unittest.TestCase):
    def test_otsu_remains_default(self):
        image = build_cases()[0]["image"]
        original = preprocess_image(image)
        explicit = preprocess_image(image, threshold_method="otsu")
        self.assertTrue(np.array_equal(original, explicit))

    def test_dark_particles_on_gradient(self):
        self.check_gradient("dark")

    def test_bright_particles_on_gradient(self):
        self.check_gradient("light")

    def check_gradient(self, polarity):
        case = create_low_contrast_case(polarity)
        for method in ("contours", "watershed"):
            with self.subTest(polarity=polarity, method=method):
                contours, mask = segment_particles(
                    case["image"], method=method,
                    polarity=polarity,
                    threshold_method="adaptive"
                )
                measurements = measure_particles(contours, case["image"].shape)
                metrics, _ = evaluate_measurements(case["truth"], measurements)
                self.assertEqual(metrics["Matched"], 5)
                self.assertEqual(metrics["Missed"], 0)
                self.assertEqual(metrics["Unmatched detections"], 0)
                self.assertLess(metrics["Mean diameter error (%)"], 10)
                self.assertEqual(mask.dtype, np.uint8)

    def test_uniform_image_has_no_adaptive_foreground(self):
        image = np.full((100, 100, 3), 127, dtype=np.uint8)
        for polarity in ("dark", "light"):
            with self.subTest(polarity=polarity):
                contours, mask = segment_particles(
                    image, polarity=polarity, threshold_method="adaptive"
                )
                self.assertEqual(len(contours), 0)
                self.assertEqual(cv2.countNonZero(mask), 0)

    def test_invalid_adaptive_settings(self):
        image = build_cases()[0]["image"]
        for options in (
            {"adaptive_block_size": 20},
            {"adaptive_block_size": 1},
            {"adaptive_offset": 0},
            {"adaptive_offset": -5},
        ):
            with self.subTest(options=options):
                with self.assertRaises(ValueError):
                    preprocess_image(image, threshold_method="adaptive", **options)

    def test_detection_metrics(self):
        truth = [
            {"id": 1, "x": 25, "y": 25, "diameter": 20},
            {"id": 2, "x": 75, "y": 25, "diameter": 20},
        ]
        measurements = [
            {"particle_id": 1, "centroid_x": 25, "centroid_y": 25,
             "diameter_px": 20},
            {"particle_id": 2, "centroid_x": 100, "centroid_y": 100,
             "diameter_px": 10},
        ]
        metrics, _ = evaluate_measurements(truth, measurements)
        self.assertEqual(metrics["Matched"], 1)
        self.assertEqual(metrics["Precision (%)"], 50)
        self.assertEqual(metrics["Recall (%)"], 50)
        self.assertEqual(metrics["F1-score (%)"], 50)

        empty, _ = evaluate_measurements(truth, [])
        self.assertIsNone(empty["Precision (%)"])
        self.assertEqual(empty["Recall (%)"], 0)
        self.assertEqual(empty["F1-score (%)"], 0)


if __name__ == "__main__":
    unittest.main()
