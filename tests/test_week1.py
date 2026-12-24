"""Unit tests for the Week 1 Python + OpenCV preprocessing, contours, and visualization."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import cv2
import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

from capture import FrameSource  # noqa: E402
from contours import (  # noqa: E402
    annotate_contours,
    find_particle_contours,
    format_metrics_table,
    measure_contours,
)
from preprocess import PreprocessConfig, preprocess_frame  # noqa: E402
from synthetic import generate_synthetic_scene  # noqa: E402


def make_synthetic_image() -> np.ndarray:
    """Create a 480x640 white image with 4 dark circles and 1 tiny 2x2 noise dot."""
    img = np.full((480, 640, 3), 245, dtype=np.uint8)
    circles = [
        ((120, 140), 22),
        ((280, 150), 34),
        ((460, 180), 45),
        ((220, 340), 28),
    ]
    for center, radius in circles:
        cv2.circle(img, center, radius, (20, 20, 20), -1, lineType=cv2.LINE_AA)
    # Tiny speck that should be filtered out
    img[400:402, 500:502] = (20, 20, 20)
    return img


class TestWeek1Pipeline(unittest.TestCase):
    def test_otsu_preprocessing_and_contour_count(self) -> None:
        img = make_synthetic_image()
        gray, blurred, mask = preprocess_frame(img, PreprocessConfig(use_adaptive=False))

        self.assertEqual(gray.shape, (480, 640))
        self.assertEqual(blurred.shape, (480, 640))
        self.assertEqual(set(np.unique(mask).tolist()), {0, 255})

        contours = find_particle_contours(mask, min_area_px=100.0)
        self.assertEqual(len(contours), 4)

        annotated, areas = annotate_contours(img, contours)
        self.assertEqual(annotated.shape, img.shape)
        self.assertEqual(len(areas), 4)
        self.assertTrue(all(a > 1000.0 for a in areas))
        # Contours are sorted largest-to-smallest
        self.assertEqual(areas, sorted(areas, reverse=True))

    def test_adaptive_threshold_uneven_lighting(self) -> None:
        img = make_synthetic_image()
        # Add left-to-right shading gradient
        gradient = np.linspace(0, 75, 640, dtype=np.uint8)[None, :, None]
        shaded = np.clip(img.astype(np.int16) - gradient, 0, 255).astype(np.uint8)

        cfg = PreprocessConfig(use_adaptive=True, adaptive_block_size=71, adaptive_c=10)
        _, _, mask = preprocess_frame(shaded, cfg)
        contours = find_particle_contours(mask, min_area_px=100.0)
        self.assertEqual(len(contours), 4)

    def test_synthetic_scene_and_particle_metrics(self) -> None:
        img, placed = generate_synthetic_scene(count=8, seed=42)
        self.assertEqual(placed, 8)

        _, _, mask = preprocess_frame(img, PreprocessConfig(use_adaptive=False))
        contours = find_particle_contours(mask, min_area_px=80.0)
        self.assertEqual(len(contours), placed)

        metrics = measure_contours(contours)
        self.assertEqual(len(metrics), placed)
        self.assertTrue(all(m.equiv_diameter_px > 20.0 for m in metrics))
        self.assertTrue(all(m.aspect_ratio > 0.0 for m in metrics))

        table = format_metrics_table(metrics)
        self.assertIn("Equiv Diam (px)", table)
        self.assertIn(f"count={placed}", table)

    def test_frame_source_and_headless_cli(self) -> None:
        img = make_synthetic_image()
        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = Path(tmpdir) / "sample.png"
            cv2.imwrite(str(img_path), img)

            src = FrameSource(source=str(img_path))
            ok, loaded = src.read()
            src.release()
            self.assertTrue(ok)
            self.assertIsNotNone(loaded)

            proc = subprocess.run(
                [
                    sys.executable,
                    str(SRC_DIR / "week1_demo.py"),
                    "--input",
                    str(img_path),
                    "--headless",
                    "--min-area",
                    "100",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("Objects=4", proc.stdout)

    def test_synthetic_cli_saves_visual_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "outputs"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SRC_DIR / "week1_demo.py"),
                    "--synthetic",
                    "--headless",
                    "--save-output",
                    str(out_dir),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("Objects=9", proc.stdout)
            pipeline_png = out_dir / "week1_pipeline.png"
            annotated_png = out_dir / "week1_annotated.png"
            self.assertTrue(pipeline_png.exists() and pipeline_png.stat().st_size > 0)
            self.assertTrue(annotated_png.exists() and annotated_png.stat().st_size > 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
