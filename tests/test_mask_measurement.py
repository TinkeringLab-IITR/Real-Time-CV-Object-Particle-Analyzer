import math
import unittest

import cv2
import numpy as np

from src.instance_masks import InstanceMask
from src.measurements import calibration_from_reference, measure_instances, measure_particles
from src.real_benchmark import evaluate_masks
from src.segmentation import segment_particles
from src.reliability_lab import build_cases
from src.visualization import create_overlay


class MaskMeasurementTests(unittest.TestCase):
    def test_small_disc_diameter_matches_pixel_reference(self):
        for d in (8, 12, 20, 50):
            with self.subTest(diameter=d):
                a = np.zeros((128, 128), dtype=np.uint8)
                cv2.circle(a, (64, 64), d // 2, 1, -1)
                count = cv2.countNonZero(a)
                instance = InstanceMask.from_mask(a)
                measurement = measure_instances([instance], a.shape)[0]
                self.assertEqual(measurement["area_px2"], count)
                self.assertAlmostEqual(measurement["diameter_px"], math.sqrt(4 * count / math.pi))
                self.assertEqual(measurement["area_source"], "instance_mask")
                self.assertEqual((measurement["centroid_x"], measurement["centroid_y"]), (64, 64))

    def test_ring_hole_is_not_measured(self):
        a = np.zeros((128, 128), dtype=np.uint8)
        cv2.circle(a, (64, 64), 35, 1, -1)
        cv2.circle(a, (64, 64), 20, 0, -1)
        m = InstanceMask.from_mask(a)
        measured = measure_instances([m], a.shape)[0]
        self.assertEqual(measured["area_px2"], cv2.countNonZero(a))
        labels = a.astype(np.uint16) * 420
        result, matches = evaluate_masks([m], [measured], labels)
        self.assertEqual(result["f1_pct"], 100)
        self.assertEqual(matches[0]["iou"], 1)
        self.assertEqual(matches[0]["diameter_abs_error_pct"], 0)

    def test_contour_fallback_has_provenance_and_pixel_area(self):
        contour = np.array([[[10, 10]], [[29, 10]], [[29, 29]], [[10, 29]]], np.int32)
        p = measure_particles([contour], (50, 50))[0]
        self.assertEqual(p["area_px2"], 400)
        self.assertEqual(p["area_source"], "rasterized_contour")

    def test_classical_contour_pipeline_preserves_unrepaired_hole(self):
        image = np.full((160, 160, 3), 240, dtype=np.uint8)
        cv2.circle(image, (80, 80), 50, (25, 25, 25), -1)
        cv2.circle(image, (80, 80), 25, (240, 240, 240), -1)
        contours, foreground, instances = segment_particles(
            image, method="contours", repair_mask=False, return_instances=True)
        self.assertEqual(len(instances), 1)
        instance = instances[0]
        np.testing.assert_array_equal(instance.to_full_mask(image.shape), foreground > 0)
        self.assertFalse(instance.to_full_mask(image.shape)[80, 80])
        measured = measure_particles(contours, image.shape, instances=instances)
        self.assertEqual(measured[0]["area_px2"], int(np.count_nonzero(foreground)))
        overlay = create_overlay(image, contours, measured, False, instances=instances)
        np.testing.assert_array_equal(overlay[80, 80], image[80, 80])

    def test_all_methods_keep_instances_aligned_and_nonoverlapping(self):
        for case in build_cases()[:2]:
            image = case["image"]
            for method in ("contours", "watershed", "peak_watershed", "edge_watershed"):
                with self.subTest(case=case["name"], method=method):
                    contours, _, instances = segment_particles(image, method, return_instances=True)
                    self.assertEqual(len(contours), len(instances))
                    self.assertGreater(len(instances), 0)
                    total = np.zeros(image.shape[:2], dtype=np.int32)
                    measured = measure_particles(contours, image.shape, instances=instances)
                    for c, m, p in zip(contours, instances, measured):
                        self.assertEqual(cv2.boundingRect(c), m.bounds)
                        self.assertEqual(p["area_px2"], m.area)
                        total[m.slices(image.shape)] += m.pixels
                    self.assertLessEqual(total.max(), 1)

    def test_calibrated_dimensions_and_single_pixel(self):
        m = InstanceMask(2, 3, np.ones((1, 1), dtype=bool))
        p = measure_instances([m], (10, 10), scale=0.5)[0]
        self.assertEqual(p["area_um2"], 0.25)
        self.assertAlmostEqual(p["diameter_um"], p["diameter_px"] * 0.5)
        self.assertIn("Boundary geometry under-resolved", p["quality_warning"])
        for bad in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                calibration_from_reference(bad, 1)

    def test_evaluation_rejects_wrong_mask_measurement(self):
        mask = np.ones((2, 2), dtype=bool)
        instance = InstanceMask.from_mask(mask)
        measured = measure_instances([instance], mask.shape)
        measured[0]["area_px2"] += 1
        with self.assertRaises(ValueError):
            evaluate_masks([instance], measured, mask.astype(np.uint16))


if __name__ == "__main__":
    unittest.main()
