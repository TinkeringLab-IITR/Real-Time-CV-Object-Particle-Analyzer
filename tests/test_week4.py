"""Unit tests for Week 4: lighting stress robustness, demo video recording, unified CLI, and packaging."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import cv2

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from lighting_benchmark import run_lighting_benchmark  # noqa: E402
from record_demo import record_demo_video  # noqa: E402


class TestWeek4PolishAndDemo(unittest.TestCase):
    def test_lighting_stress_benchmark_passes_all_conditions(self) -> None:
        coins_path = REPO_ROOT / "data" / "sample_coins.jpg"
        with tempfile.TemporaryDirectory() as tmpdir:
            results, png_path, json_path = run_lighting_benchmark(
                image_path=str(coins_path),
                output_dir=tmpdir,
                expected_count=8,
                ref_diameter_mm=28.0,
            )
            self.assertEqual(len(results), 6)
            self.assertTrue(png_path.exists() and png_path.stat().st_size > 20_000)
            self.assertTrue(json_path.exists())

            report = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(report["robust_passes"], 6)
            for r in results:
                self.assertTrue(r.passed, f"Failed under {r.condition}: count={r.robust_count}, drift={r.diam_error_mm}")

    def test_record_demo_video_and_preview(self) -> None:
        coins_path = REPO_ROOT / "data" / "sample_coins.jpg"
        with tempfile.TemporaryDirectory() as tmpdir:
            video_path, preview_path, n_frames = record_demo_video(
                coins_path=str(coins_path),
                output_dir=tmpdir,
                fps=12,
            )
            self.assertTrue(video_path.exists() and video_path.stat().st_size > 50_000)
            self.assertTrue(preview_path.exists() and preview_path.stat().st_size > 20_000)
            self.assertGreater(n_frames, 80)

            cap = cv2.VideoCapture(str(video_path))
            self.assertTrue(cap.isOpened())
            ok, first_frame = cap.read()
            cap.release()
            self.assertTrue(ok and first_frame is not None)
            self.assertEqual(first_frame.shape, (720, 1280, 3))

    def test_unified_cli_help_and_pyproject_present(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(SRC_DIR / "main.py"), "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("Available commands:", proc.stdout)
        self.assertIn("benchmark", proc.stdout)
        self.assertIn("record-demo", proc.stdout)
        self.assertTrue((REPO_ROOT / "pyproject.toml").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
