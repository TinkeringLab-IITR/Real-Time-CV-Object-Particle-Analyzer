import math
import unittest

import cv2
import numpy as np

from analyzer import DEMO, PHOTO, read_image
from measurement import detect, errors, scale


class Measurements(unittest.TestCase):
    def test_demo(self):
        factor = scale(*DEMO[:2], 145)
        self.assertAlmostEqual(math.dist(*DEMO[2:])*factor, 19.85, places=2)
        for length in (0, -1, math.nan):
            with self.assertRaises(ValueError):
                scale(*DEMO[:2], length)
        with self.assertRaises(ValueError):
            scale((1, 2), (1, 2), 145)

    @unittest.skipUnless(PHOTO.exists(), "Local photo optional")
    def test_local_photo(self):
        self.assertEqual(read_image(PHOTO).shape[:2], (2048, 945))

    def test_rectangles(self):
        for angle in (0, 28, 73):
            frame = np.full((480, 640, 3), 255, np.uint8)
            box = cv2.boxPoints(((320, 240), (200, 100), angle))
            cv2.fillConvexPoly(frame, np.int32(box), (0, 0, 0))
            for image, light in [(frame, False), (255-frame, True)]:
                boxes, ms = detect(image, light)
                self.assertEqual(len(boxes), 1)
                self.assertLess(max(errors(boxes[0][1], cv2.minAreaRect(np.int32(box))[1])), 2)
                self.assertGreater(ms, 0)

    def test_reject(self):
        frame = np.full((480, 640, 3), 255, np.uint8)
        self.assertFalse(detect(frame)[0])
        cv2.circle(frame, (300, 200), 75, (0, 0, 0), -1)
        cv2.rectangle(frame, (0, 20), (100, 80), (0, 0, 0), -1)
        boxes, _ = detect(frame)
        self.assertEqual({reason for _, _, reason in boxes}, {"irregular", "clipped"})
        self.assertTrue(all(dims is None for _, dims, _ in boxes))

    def test_errors(self):
        self.assertEqual(errors((5, 11), (10, 3)), [2, 1])
