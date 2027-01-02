import math
import unittest

import numpy as np

from src.instance_masks import InstanceMask


class InstanceMaskTests(unittest.TestCase):
    def test_crop_offset_area_and_centroid(self):
        a = np.zeros((12, 16), dtype=bool)
        a[3:8, 7:12] = True
        a[5, 9] = False
        m = InstanceMask.from_mask(a, x=10, y=20)
        self.assertEqual(m.bounds, (17, 23, 5, 5))
        self.assertEqual(m.area, 24)
        self.assertAlmostEqual(m.diameter, math.sqrt(96 / math.pi))
        self.assertEqual(m.centroid, (19.0, 25.0))
        expected = np.zeros((40, 40), dtype=bool)
        expected[20:32, 10:26] = a
        np.testing.assert_array_equal(m.to_full_mask(expected.shape), expected)

    def test_disconnected_mask_is_one_instance(self):
        a = np.zeros((10, 10), dtype=bool)
        a[1:3, 1:3] = True
        a[7:9, 7:9] = True
        m = InstanceMask.from_mask(a)
        self.assertEqual(m.area, 8)
        self.assertEqual(m.centroid, (4.5, 4.5))
        np.testing.assert_array_equal(m.to_full_mask(a.shape), a)

    def test_input_is_copied_and_immutable(self):
        a = np.ones((3, 3), dtype=bool)
        m = InstanceMask.from_mask(a)
        a[:] = False
        self.assertEqual(m.area, 9)
        with self.assertRaises(ValueError):
            m.pixels[0, 0] = False

    def test_invalid_masks_and_bounds(self):
        for a in (np.zeros((3, 3)), np.ones((2, 2, 3))):
            with self.assertRaises(ValueError):
                InstanceMask.from_mask(a)
        with self.assertRaises(ValueError):
            InstanceMask(-1, 0, np.ones((2, 2)))
        with self.assertRaises(ValueError):
            InstanceMask(3, 3, np.ones((2, 2))).to_full_mask((4, 4))


if __name__ == "__main__":
    unittest.main()
