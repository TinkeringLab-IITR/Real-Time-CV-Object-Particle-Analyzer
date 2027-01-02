import unittest
from types import SimpleNamespace

import numpy as np

from src.yolo_inference import extract_instances
from src.evaluate_yolo_validation import distribution_errors, match_row, summarize


class YoloMaskTests(unittest.TestCase):
    def test_mask_alignment_and_holes(self):
        data = np.zeros((3, 10, 10), dtype=np.uint8)
        data[0, 1:5, 1:5] = 1
        data[0, 2, 2] = 0
        data[1, 6:8, 6:8] = 1
        result = SimpleNamespace(orig_shape=(10, 10), masks=SimpleNamespace(data=data),
                                 boxes=SimpleNamespace(conf=np.array([.8, .6, .4])))
        masks = extract_instances(result, (10, 10, 3))
        self.assertEqual([i.area for i in masks.instances], [15, 4])
        self.assertEqual(masks.scores, [.8, .6])
        self.assertEqual(masks.empty_scores, [.4])
        self.assertFalse(masks.instances[0].to_full_mask((10, 10))[2, 2])

    def test_reject_mismatched_dimensions(self):
        result = SimpleNamespace(orig_shape=(10, 10),
                                 boxes=SimpleNamespace(conf=np.array([.8])),
                                 masks=SimpleNamespace(data=np.ones((1, 5, 5))))
        with self.assertRaises(ValueError):
            extract_instances(result, (10, 10))

    def test_empty_result(self):
        result = SimpleNamespace(orig_shape=(10, 10), boxes=SimpleNamespace(conf=[]), masks=None)
        self.assertEqual(extract_instances(result, (10, 10)).instances, [])

    def test_filtered_matching_recomputes_matches(self):
        data = np.array([np.eye(10), np.ones((10, 10))])
        result = SimpleNamespace(orig_shape=(10, 10), boxes=SimpleNamespace(conf=[.8, .2]),
                                 masks=SimpleNamespace(data=data))
        pred = extract_instances(result, (10, 10))
        areas = {1: 10, 2: 100}
        match = lambda graph: [(i, i+1, 1.0) for i in graph]
        high = match_row(pred, {0: [], 1: []}, areas, .5, match)
        self.assertEqual((high["tp"], high["fp"], high["fn"]), (1, 0, 1))
        low = match_row(pred, {0: [], 1: []}, areas, .1, match)
        self.assertEqual(low["matched_diameter_error_px_sum"], 0)
        self.assertEqual(low["d50_error_pct"], 0)
        low.update(model="fixture", imgsz=640, prediction_ms=1)
        row = summarize([low])[0]
        self.assertEqual(row["f1_pct"], 100)
        self.assertEqual(row["count_mae"], 0)

    def test_missing_distribution_not_reported_as_zero_error(self):
        self.assertEqual(distribution_errors([1, 2], []), [None, None, None])


if __name__ == "__main__":
    unittest.main()
