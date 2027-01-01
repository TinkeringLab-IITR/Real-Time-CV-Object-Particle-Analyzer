"""Foreground-mask checks using generated images and known pixel boundaries."""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from preprocess import prepare_mask


class PreprocessTest(unittest.TestCase):
    def setUp(self):
        self.truth = np.zeros((180, 240), np.uint8)
        for center in [(55, 62), (125, 112), (192, 48)]:
            cv2.circle(self.truth, center, 15, 255, -1)

    def check_mask(self, image, expected_mode, *, allow_blurred_edges=False, **options):
        source = image.copy()
        mask, mode = prepare_mask(image, **options)
        self.assertEqual(mode, expected_mode)
        np.testing.assert_array_equal(image, source)
        self.assertEqual(mask.dtype, np.uint8)
        self.assertEqual(mask.shape, self.truth.shape)
        self.assertTrue(np.isin(mask, [0, 255]).all())
        if allow_blurred_edges:
            # With a low colour threshold the 3x3 blur includes a rim of
            # background pixels. Check the full interior and the rim width.
            outer = cv2.dilate(self.truth, np.ones((3, 3), np.uint8))
            self.assertTrue(np.all(mask >= self.truth))
            self.assertTrue(np.all(mask <= outer))
        else:
            intersection = np.count_nonzero(mask & self.truth)
            union = np.count_nonzero(mask | self.truth)
            self.assertGreater(intersection / union, 0.97)
        return mask

    def test_dark_and_bright_particles(self):
        gray = np.where(self.truth, 35, 225).astype(np.uint8)
        for sample in (gray, 255 - gray):
            with self.subTest(background=sample[0, 0]):
                self.check_mask(cv2.cvtColor(sample, cv2.COLOR_GRAY2BGR), "otsu")

    def test_lighting_gradient(self):
        ramp = np.linspace(110, 235, self.truth.shape[1])
        gray = (ramp - (self.truth > 0) * 90).astype(np.uint8)
        self.check_mask(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), "flatten")

    def test_similar_brightness_different_colours(self):
        # These BGR colours have the same rounded grayscale intensity.
        image = np.full((*self.truth.shape, 3), (210, 110, 40), np.uint8)
        image[self.truth > 0] = (26, 110, 110)
        self.assertEqual(np.ptp(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)), 0)
        self.check_mask(image, "background", allow_blurred_edges=True)
        self.check_mask(image, "background", blur_ksize=1)

    def test_flat_and_noisy_empty_fields(self):
        rng = np.random.default_rng(14)
        noise = rng.normal(120, 8, self.truth.shape).astype(np.uint8)
        for gray in (np.zeros_like(noise), np.full_like(noise, 255), noise):
            with self.subTest(mean=gray.mean()):
                mask, _ = prepare_mask(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
                # The noise cutoff can leave isolated pixels. None should
                # form a component as large as the default 5 px² area filter.
                sizes = cv2.connectedComponentsWithStats(mask)[2][1:, cv2.CC_STAT_AREA]
                self.assertTrue(np.all(sizes < 5))
                clean, _ = prepare_mask(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), open_iter=1)
                self.assertFalse(clean.any())

    def test_caption_bar_is_excluded(self):
        gray = np.where(self.truth, 25, 245).astype(np.uint8)
        gray[-14:] = 15
        mask = self.check_mask(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), "otsu")
        self.assertFalse(mask[-14:].any())

    def test_opening_removes_an_isolated_speck(self):
        gray = self.truth.copy()
        gray[12, 15] = 255
        mask = self.check_mask(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), "otsu",
                               blur_ksize=1, open_iter=1)
        self.assertEqual(mask[12, 15], 0)

    def test_invalid_mode(self):
        image = cv2.cvtColor(self.truth, cv2.COLOR_GRAY2BGR)
        with self.assertRaisesRegex(ValueError, "mode"):
            prepare_mask(image, mode="unknown")


if __name__ == "__main__":
    unittest.main()
