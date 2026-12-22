import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.final_benchmark import HOLDOUT_IDS, PROFILES, SELECTED_IDS, split_ids
from src.measurements import measure_particles
from src.reliability_lab import build_cases, evaluate_measurements
from src.segmentation import infer_particle_polarity, segment_particles


class AdvancedSegmentationTests(unittest.TestCase):
    def test_clean_and_overlapping_particles(self):
        for case in build_cases()[:2]:
            for method in ("peak_watershed", "edge_watershed"):
                with self.subTest(case=case["name"], method=method):
                    image = case["image"]
                    contours, mask = segment_particles(
                        image, method=method, repair_mask=True, blur_sigma=2.5
                    )
                    metrics, _ = evaluate_measurements(
                        case["truth"], measure_particles(contours, image.shape)
                    )
                    self.assertEqual(metrics["Matched"], 5)
                    self.assertEqual(metrics["Unmatched detections"], 0)
                    self.assertEqual(mask.dtype, np.uint8)
                    self.assertEqual(mask.shape, image.shape[:2])

    def test_peak_watershed_suppresses_noise(self):
        case = build_cases()[2]
        contours, _ = segment_particles(
            case["image"], method="peak_watershed",
            repair_mask=True, blur_sigma=2.5
        )
        metrics, _ = evaluate_measurements(
            case["truth"], measure_particles(contours, case["image"].shape)
        )
        self.assertEqual(metrics["F1-score (%)"], 100)

    def test_uniform_images_return_no_particles(self):
        for level in (0, 127, 255):
            image = np.full((100, 100, 3), level, dtype=np.uint8)
            for method in ("contours", "watershed", "peak_watershed", "edge_watershed"):
                with self.subTest(level=level, method=method):
                    contours, mask = segment_particles(image, method=method)
                    self.assertEqual(contours, [])
                    self.assertEqual(cv2.countNonZero(mask), 0)

    def test_auto_polarity_matches_manual_for_simple_images(self):
        image = build_cases()[0]["image"]
        for pol, sample in (("dark", image), ("light", 255-image)):
            self.assertEqual(infer_particle_polarity(sample), pol)
            a, ma = segment_particles(sample, polarity="auto")
            b, mb = segment_particles(sample, polarity=pol)
            self.assertTrue(np.array_equal(ma, mb))
            self.assertEqual(len(a), len(b))

    def test_edge_method_is_independent_of_polarity_and_threshold(self):
        image = build_cases()[0]["image"]
        a, ma = segment_particles(image, method="edge_watershed", polarity="dark")
        b, mb = segment_particles(
            image, method="edge_watershed", polarity="light",
            threshold_method="adaptive", repair_mask=True
        )
        self.assertEqual(len(a), len(b))
        self.assertTrue(np.array_equal(ma, mb))

    def test_edge_mask_contains_only_accepted_contours(self):
        image = build_cases()[0]["image"]
        contours, mask = segment_particles(image, method="edge_watershed")
        expected = np.zeros(image.shape[:2], dtype=np.uint8)
        for contour in contours:
            cv2.drawContours(expected, [contour], -1, 255, cv2.FILLED)
        self.assertTrue(np.array_equal(expected, mask))

    def test_boundary_clipped_particles_stay_inside_image(self):
        case = build_cases()[7]
        image = case["image"]
        for method in ("peak_watershed", "edge_watershed"):
            contours, _ = segment_particles(
                image, method=method, repair_mask=True, blur_sigma=2.5
            )
            measured = measure_particles(contours, image.shape, scale=0.5)
            self.assertEqual(len(measured), 3)
            for c in contours:
                x, y, w, h = cv2.boundingRect(c)
                self.assertTrue(x >= 0 and y >= 0 and x+w <= image.shape[1] and y+h <= image.shape[0])
            self.assertTrue(any("Touches image boundary" in m["quality_warning"] for m in measured))
            for m in measured:
                self.assertAlmostEqual(m["diameter_um"], m["diameter_px"] * 0.5)

    def test_invalid_advanced_settings(self):
        image = build_cases()[0]["image"]
        for settings in (
            {"method": "peak_watershed", "peak_prominence": 0},
            {"method": "edge_watershed", "edge_sigma": 0},
            {"method": "edge_watershed", "edge_support": 1.5},
            {"method": "contours", "blur_sigma": -1}
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                segment_particles(image, **settings)

    def test_holdout_is_disjoint_and_frozen(self):
        self.assertFalse(set(SELECTED_IDS) & set(HOLDOUT_IDS))
        self.assertEqual(len(HOLDOUT_IDS), 8)
        self.assertEqual(len(PROFILES), 4)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "test.csv").write_text("\n".join(SELECTED_IDS + HOLDOUT_IDS))
            self.assertEqual(split_ids(root, "holdout"), HOLDOUT_IDS)
            self.assertEqual(split_ids(root, "development"), SELECTED_IDS)
            (root / "test.csv").write_text("\n".join(HOLDOUT_IDS + SELECTED_IDS))
            with self.assertRaises(ValueError):
                split_ids(root, "holdout")


if __name__ == "__main__":
    unittest.main()
