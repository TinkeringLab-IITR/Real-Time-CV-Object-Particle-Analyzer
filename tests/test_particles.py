import unittest
from types import SimpleNamespace

import numpy as np

from src.benchmark import match_masks, score_image
from src.particle_model import FrameResult, Particle, as_bgr, unpack


class ParticleTests(unittest.TestCase):
    def test_empty_prediction(self):
        gt = np.full((2, 3), 700, dtype=np.uint16)
        result = unpack(SimpleNamespace(masks=None, boxes=[]), gt.shape)
        stats, table, errors = score_image("a.png", gt, result)
        self.assertEqual((stats["FN"], stats["dice"], len(table), errors), (1, 0, 0, []))
        self.assertIn("diameter_px", table)
        self.assertEqual(match_masks(gt * 0, result)[0]["foreground_iou"], 1)

    def test_non_contiguous_ids_and_touching_masks(self):
        gt = np.zeros((10, 13), np.uint16)
        gt[2:6, 1:5], gt[2:6, 5:9] = 257, 3000
        mask = np.ones((4, 4), np.uint8)
        result = FrameResult(gt.shape, [Particle(5, 2, mask, .9), Particle(1, 2, mask, .8)])
        scores, table, pairs = score_image("a.png", gt, result)
        self.assertEqual(scores["TP"], 2)
        self.assertEqual(pairs[0]["particle_id"], 2)
        self.assertEqual(pairs[0]["gt_id"], 257)
        self.assertEqual(pairs[1]["error_diameter_px"], 0)
        self.assertFalse(table.touches_border.any())
        self.assertAlmostEqual(table.iloc[0].diameter_px, np.sqrt(64 / np.pi))

    def test_duplicate_predictions(self):
        gt = np.ones((5, 4), np.uint16)
        a = Particle(0, 0, np.ones_like(gt, np.uint8), .90)
        b = Particle(0, 0, np.ones((4, 4), np.uint8), .95)
        stats, matches = match_masks(gt, FrameResult(gt.shape, [b, a]))
        self.assertEqual(matches, [(1, 2, 1.)])
        self.assertEqual((stats["FP"], stats["foreground_iou"]), (1, 1.))

    def test_exact_half_and_zero_width(self):
        gt = np.ones((2, 4), np.uint16)
        p = Particle(0, 0, np.ones((1, 4), np.uint8), .9)
        result = FrameResult(gt.shape, [p])
        stats, matches = match_masks(gt, result)
        self.assertEqual((stats["foreground_iou"], matches), (.5, []))
        self.assertTrue(np.isnan(result.table().aspect_ratio[0]))
        self.assertTrue(result.table().touches_border[0])

    def test_frames_and_overlays(self):
        frame = np.zeros((21, 30), np.uint8)
        result = FrameResult(frame.shape, [Particle(6, 4, np.ones((5, 7), np.uint8), .9)])
        self.assertEqual(as_bgr(frame).shape, (21, 30, 3))
        self.assertTrue(result.overlay(frame, show_ids=True).any())
        self.assertFalse(frame.any())
        with self.assertRaises(ValueError):
            as_bgr(np.zeros((3, 4), float))
        with self.assertRaises(ValueError):
            result.overlay(frame[:3])


if __name__ == "__main__":
    unittest.main()
