import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.audit_worker import read_predictions, write_predictions
from src.instance_masks import InstanceMask
from src.particle_audit import audit, overlay
from src.yolo_inference import ParticlePredictions


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.labels = np.zeros((20, 21), dtype=np.uint16)
        self.labels[0:4, 0:4] = 402
        self.labels[10:14, 10:14] = 903
        self.a = InstanceMask.from_mask(self.labels == 402)
        self.b = InstanceMask.from_mask(self.labels == 903)
        self.c = InstanceMask(5, 5, np.ones((3, 3)))
        self.pred = ParticlePredictions([self.a, self.c, self.b], [.9, .35, .2], [.55])

    def test_equal_count_hides_two_errors(self):
        rows = audit(self.pred, .35, self.labels)
        self.assertEqual([r[0] for r in rows], ["Matched", "Extra", "Missed"])
        self.assertEqual(rows[-1][2], 903)
        self.assertEqual(rows[0][4], 1)
        self.assertEqual([r[0] for r in audit(self.pred, .1, self.labels)],
                         ["Matched", "Extra", "Matched"])

    def test_duplicate_has_one_match(self):
        pred = ParticlePredictions([self.a, self.a], [.9, .8], [])
        rows = audit(pred, .35, self.labels)
        self.assertEqual(sum(r[0] == "Matched" for r in rows), 1)
        self.assertEqual(sum(r[0] == "Extra" for r in rows), 1)

    def test_no_reference_no_error_claims(self):
        rows = audit(self.pred, .35)
        self.assertEqual([r[0] for r in rows], ["Prediction", "Prediction"])
        self.assertTrue(all(r[2] is None and r[4] is None for r in rows))

    def test_empty_predictions(self):
        rows = audit(self.pred, .95, self.labels)
        self.assertEqual([r[0] for r in rows], ["Missed", "Missed"])
        self.assertEqual(audit(self.pred, .95), [])

    def test_overlay_filter_and_boundary(self):
        image = np.zeros((*self.labels.shape, 3), dtype=np.uint8)
        rows = audit(self.pred, .35, self.labels)
        all_pixels = np.asarray(overlay(image, rows))
        err = np.asarray(overlay(image, rows, True))
        self.assertTrue(all_pixels[0, 0].any())
        self.assertFalse(err[0, 0].any())
        self.assertTrue(err[5, 5].any())
        self.assertTrue(err[10, 10].any())
        self.assertFalse(image.any())

    def test_mask_transfer(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "test.npz"
            for pred in (self.pred, ParticlePredictions([], [], [])):
                write_predictions(file, pred, self.labels.shape)
                loaded = read_predictions(file, self.labels.shape)
                self.assertEqual(loaded.scores, pred.scores)
                self.assertEqual(loaded.empty_scores, pred.empty_scores)
                for a, b in zip(pred.instances, loaded.instances, strict=True):
                    self.assertEqual(a.bounds, b.bounds)
                    np.testing.assert_array_equal(a.pixels, b.pixels)
                with self.assertRaises(ValueError):
                    read_predictions(file, (1, 2))


if __name__ == "__main__":
    unittest.main()
