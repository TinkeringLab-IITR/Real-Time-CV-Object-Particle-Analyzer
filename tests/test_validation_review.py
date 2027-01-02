import json
import tempfile
import unittest
from pathlib import Path

from src.evaluate_yolo_validation import validation_ids
from src.validation_review import held_out_thresholds, paired_comparison


def sample_rows():
    rows = []
    for setting in [640, 960]:
        for conf in [0.1, 0.4]:
            for i in range(3):
                correct = (i == 0) == (conf == 0.1)
                rows.append(dict(model="m", imgsz=setting, image_id=str(i), confidence=conf,
                                 tp=int(correct), fp=0, fn=int(not correct), tp75=int(correct),
                                 count_abs_error=int(not correct)))
    return rows


class ValidationReviewTests(unittest.TestCase):
    def test_excludes_scored_image_from_threshold_fit(self):
        rows = sample_rows()
        a = held_out_thresholds(rows)
        self.assertEqual(a[0]["picked_confidence"], 0.4)
        for r in rows:
            if r["image_id"] == "0":
                r.update(tp=10000, fn=0, fp=0)
        self.assertEqual(held_out_thresholds(rows)[0]["picked_confidence"], 0.4)

    def test_paired_identical_settings(self):
        result = paired_comparison(held_out_thresholds(sample_rows()), draws=100)
        self.assertEqual(len(result), 3)
        for r in result:
            self.assertEqual((r["A_minus_B"], r["resample_p025"], r["resample_p975"]), (0,0,0))

    def test_incomplete_and_duplicate_scores_rejected(self):
        rows = sample_rows()
        for bad in [rows[1:], rows + [rows[0]]]:
            with self.assertRaises(ValueError):
                held_out_thresholds(bad)

    def test_same_size_split_swap_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = [str(i) for i in range(465)]
            split = {"train": names[:311], "val": names[311:366], "test": names[366:449]}
            for k, ids in split.items():
                d = root / "images" / k
                d.mkdir(parents=True)
                for i in ids:
                    (d / (i + ".png")).touch()
            (root / "train.csv").write_text("\n".join(names[:366]))
            (root / "test.csv").write_text("\n".join(names[366:]))
            f = root / "summary.json"
            f.write_text(json.dumps(dict(splits=split, previous_development_ids=names[449:457],
                                         previous_holdout_ids=names[457:])))
            self.assertEqual(len(validation_ids(root, root, f)), 55)
            d = root / "images"
            (d / "train/0.png").rename(d / "val/0.png")
            (d / "val/311.png").rename(d / "train/311.png")
            with self.assertRaisesRegex(ValueError, "differ"):
                validation_ids(root, root, f)


if __name__ == "__main__":
    unittest.main()
