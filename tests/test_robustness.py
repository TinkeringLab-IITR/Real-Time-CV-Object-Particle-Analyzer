import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.measurements import measure_particles, calibration_from_reference
from src.particle_stats import calculate_statistics
from src.reliability_lab import build_cases, flag_split_regions
from src.segmentation import segment_particles, preprocess_image
from src.visualization import create_overlay


class RobustnessTests(unittest.TestCase):
    def setUp(self):
        self.clean, self.overlap = build_cases()[:2]

    def test_default_segmentation_counts(self):
        for case, expected in [
            (self.clean, (5, 5)),
            (self.overlap, (3, 5))
        ]:
            for method, count in zip(("contours", "watershed"), expected):
                contours, _ = segment_particles(case["image"], method=method)
                self.assertEqual(len(contours), count)

    def test_contrast_enhancement_is_optional(self):
        image = self.clean["image"]
        with patch("src.segmentation.cv2.createCLAHE",
                   wraps=cv2.createCLAHE) as clahe:
            preprocess_image(image, enhance_contrast=False)
            clahe.assert_not_called()

            contours, mask = segment_particles(
                image, method="contours", enhance_contrast=True
            )
            clahe.assert_called_once()
            self.assertEqual(len(contours), 5)
            self.assertEqual(mask.shape, image.shape[:2])

    def test_hollow_mask_repair_fills_enclosed_hole(self):
        image = np.full((160, 160, 3), 240, dtype=np.uint8)
        cv2.circle(image, (80, 80), 45, (25, 25, 25), 10)
        original = preprocess_image(image, repair_mask=False)
        repaired = preprocess_image(image, repair_mask=True)
        self.assertEqual(int(original[80, 80]), 0)
        self.assertEqual(int(repaired[80, 80]), 255)
        self.assertEqual(int(repaired[0, 0]), 0)

    def test_shape_profile_only_changes_shape_warnings(self):
        contour = np.array([
            [[0, 30]], [[100, 30]], [[100, 45]], [[0, 45]]
        ], dtype=np.int32)

        rounded = measure_particles([contour], (150, 150, 3))[0]
        irregular = measure_particles(
            [contour], (150, 150, 3), shape_profile="rod-like / irregular"
        )[0]

        self.assertIn("Low circularity", rounded["quality_warning"])
        self.assertIn("Highly elongated", rounded["quality_warning"])
        self.assertNotIn("Low circularity", irregular["quality_warning"])
        self.assertNotIn("Highly elongated", irregular["quality_warning"])
        self.assertIn("Touches image boundary", irregular["quality_warning"])

        for key in rounded:
            if key != "quality_warning":
                self.assertEqual(rounded[key], irregular[key])

    def test_hidden_ids_keep_warning_boundaries(self):
        image = self.overlap["image"]
        contours, mask = segment_particles(image, method="watershed")
        particles = measure_particles(contours, image.shape)
        flag_split_regions(contours, mask, particles)
        self.assertTrue(any(
            "Separated region" in p["quality_warning"] for p in particles
        ))

        with patch("src.visualization.cv2.putText",
                   wraps=cv2.putText) as put_text:
            hidden = create_overlay(image, contours, particles, show_ids=False)
            put_text.assert_not_called()
            visible = create_overlay(image, contours, particles, show_ids=True)
            self.assertEqual(put_text.call_count, len(particles))

        self.assertTrue(np.any(np.all(hidden == (0, 0, 255), axis=2)))
        self.assertFalse(np.array_equal(image, hidden))
        self.assertFalse(np.array_equal(visible, hidden))

    def test_calibration_and_empty_results(self):
        image = self.clean["image"]
        contours, _ = segment_particles(image, method="contours")
        scale = calibration_from_reference(50, 100)
        measurements = measure_particles(contours, image.shape, scale)
        stats = calculate_statistics(measurements, calibrated=True)
        expected = calculate_statistics(measurements)["d50"] * scale
        self.assertAlmostEqual(stats["d50"], expected)
        self.assertEqual(stats["unit"], "µm")

        contours, _ = segment_particles(
            image, method="watershed", min_area=1000000
        )
        self.assertEqual(contours, [])
        self.assertEqual(calculate_statistics([]), {})
        self.assertTrue(np.array_equal(create_overlay(image, [], []), image))


if __name__ == "__main__":
    unittest.main()
