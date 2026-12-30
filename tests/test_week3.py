"""Unit tests for Week 3: reference calibration (mm), shape/noise filtering, D10/D50/D90 stats, and exports."""

import csv
import json
from pathlib import Path
import py_compile
import subprocess
import sys
import tempfile
import unittest
import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from analytics import (  # noqa: E402
    FilterConfig,
    compute_statistics,
    export_csv,
    export_json_summary,
    filter_contours_with_stats,
)
from calibration import (  # noqa: E402
    calibrate_from_reference_object,
    convert_to_physical_metrics,
)
from contours import find_particle_contours, measure_contours  # noqa: E402
from preprocess import PreprocessConfig, preprocess_frame  # noqa: E402
from week3_analyzer import analyze_frame_physical  # noqa: E402


class TestWeek3Analytics(unittest.TestCase):
    def test_reference_calibration_and_physical_units(self) -> None:
        coins_path = REPO_ROOT / "data" / "sample_coins.jpg"
        img = cv2.imread(str(coins_path))
        self.assertIsNotNone(img)

        overlay, physical, cal, stats, report = analyze_frame_physical(
            img,
            filter_cfg=FilterConfig(min_area_px=200.0, min_circularity=0.65, min_solidity=0.80),
            use_watershed=True,
            ref_diameter_mm=28.0,
            ref_id=1,
        )

        self.assertEqual(overlay.shape, img.shape)
        self.assertEqual(stats.count, 8)
        self.assertEqual(report.rejected_count, 0)
        # Reference object (#1) must measure exactly 28.0 mm after calibration
        self.assertTrue(physical[0].is_reference)
        self.assertAlmostEqual(physical[0].equiv_diameter_mm, 28.0, places=2)
        self.assertGreater(cal.pixels_per_mm, 5.0)
        # Percentiles must be ordered: min <= D10 <= D50 <= D90 <= max
        self.assertLessEqual(stats.min_diam_mm, stats.d10_mm)
        self.assertLessEqual(stats.d10_mm, stats.d50_mm)
        self.assertLessEqual(stats.d50_mm, stats.d90_mm)
        self.assertLessEqual(stats.d90_mm, stats.max_diam_mm)
        self.assertGreater(stats.mean_circularity, 0.80)

    def test_shape_and_border_noise_filtering(self) -> None:
        # Build synthetic mask with: 1 clean circle, 1 border-clipped circle, 1 thin jagged scratch, 1 tiny speck
        mask = np.zeros((300, 400), dtype=np.uint8)
        cv2.circle(mask, (200, 150), 30, 255, -1)          # clean circle (kept)
        cv2.circle(mask, (8, 150), 25, 255, -1)            # border-touching (rejected)
        cv2.line(mask, (280, 40), (360, 220), 255, 3)      # thin line / low circularity (rejected)
        mask[250:253, 50:53] = 255                         # tiny speck (rejected)

        raw = find_particle_contours(mask, min_area_px=1.0)
        self.assertEqual(len(raw), 4)

        report = filter_contours_with_stats(
            raw,
            mask.shape,
            FilterConfig(
                min_area_px=100.0,
                min_circularity=0.60,
                min_solidity=0.80,
                exclude_border_touching=True,
            ),
        )
        self.assertEqual(len(report.kept_contours), 1)
        self.assertEqual(report.rejected_count, 3)
        self.assertEqual(report.reasons["too_small"], 1)
        self.assertEqual(report.reasons["border_touching"], 1)
        self.assertEqual(report.reasons["low_circularity"], 1)

    def test_csv_json_export_and_week3_cli(self) -> None:
        coins_path = REPO_ROOT / "data" / "sample_coins.jpg"
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "week3_out"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SRC_DIR / "week3_analyzer.py"),
                    "--input",
                    str(coins_path),
                    "--ref-mm",
                    "28.0",
                    "--min-area",
                    "200",
                    "--headless",
                    "--save-output",
                    str(out_dir),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("D50=", proc.stdout)
            dash_png = out_dir / "week3_analytics_dashboard.png"
            csv_file = out_dir / "week3_measurements.csv"
            json_file = out_dir / "week3_summary.json"
            self.assertTrue(dash_png.exists() and dash_png.stat().st_size > 10_000)
            self.assertTrue(csv_file.exists())
            self.assertTrue(json_file.exists())

            with csv_file.open("r", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 8)
            self.assertEqual(rows[0]["is_reference"], "True")

            summary = json.loads(json_file.read_text(encoding="utf-8"))
            self.assertEqual(summary["statistics"]["count"], 8)
            self.assertAlmostEqual(summary["calibration"]["reference_known_mm"], 28.0)

    def test_streamlit_app_compiles_cleanly(self) -> None:
        # Verify syntax of the optional Streamlit UI without requiring streamlit to be installed
        py_compile.compile(str(SRC_DIR / "app_streamlit.py"), doraise=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
