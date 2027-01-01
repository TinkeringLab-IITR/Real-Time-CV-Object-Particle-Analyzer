"""Geometry and calibration checks independent of the particle detector."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from measure import measure_contours, size_stats
from utils import calibrate, resize_to_width


class MeasurementTest(unittest.TestCase):
    def test_reference_scale(self):
        self.assertAlmostEqual(calibrate(100, 250), 0.4)
        for invalid in (0, -1, np.nan, np.inf):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    calibrate(invalid, 250)
                with self.assertRaises(ValueError):
                    calibrate(100, invalid)

    def test_rectangle_at_half_resolution(self):
        image = np.zeros((120, 240, 3), np.uint8)
        small, factor = resize_to_width(image, max_width=120)
        self.assertEqual(small.shape[:2], (60, 120))
        # A 20 x 10 rectangle in the preview is 40 x 20 original pixels.
        contour = np.array([[10, 10], [30, 10], [30, 20], [10, 20]], np.int32)
        row = measure_contours([contour], um_per_px=0.4, pixel_scale=1 / factor).iloc[0]
        self.assertEqual((row.centroid_x, row.centroid_y), (40, 30))
        self.assertEqual(row.area_px, 800)
        self.assertAlmostEqual(row.area_um2, 128)
        self.assertAlmostEqual(row.equiv_diameter_um, 2 * np.sqrt(128 / np.pi))
        self.assertEqual(row.aspect_ratio, 2)

    def test_empty_and_zero_area_contours(self):
        line = np.array([[0, 0], [10, 10]], np.int32)
        for contours in ([], [line]):
            with self.subTest(count=len(contours)):
                table = measure_contours(contours)
                self.assertTrue(table.empty)
                self.assertEqual(size_stats(table), {})

    def test_percentiles_in_selected_units(self):
        squares = [np.array([[0, 0], [s, 0], [s, s], [0, s]], np.int32)
                   for s in (10, 20, 30)]
        stats = size_stats(measure_contours(squares, um_per_px=0.5))
        self.assertEqual(stats["count"], 3)
        for key, length in [("D10", 12), ("D50", 20), ("D90", 28)]:
            with self.subTest(percentile=key):
                self.assertAlmostEqual(stats[key], length / np.sqrt(np.pi))


if __name__ == "__main__":
    unittest.main()
