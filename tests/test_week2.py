"""Unit tests for Week 2: Watershed touching-particle separation and real-time centroid tracking."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import cv2

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from contours import find_particle_contours  # noqa: E402
from preprocess import PreprocessConfig, preprocess_frame  # noqa: E402
from synthetic import SyntheticParticleStream, generate_touching_scene  # noqa: E402
from tracker import CentroidTracker  # noqa: E402
from watershed import WatershedConfig, segment_watershed  # noqa: E402


class TestWeek2Pipeline(unittest.TestCase):
    def test_watershed_separates_touching_particles(self) -> None:
        img, expected_count = generate_touching_scene()
        self.assertEqual(expected_count, 10)

        _, _, mask = preprocess_frame(img, PreprocessConfig(use_adaptive=False))
        naive_contours = find_particle_contours(mask, min_area_px=80.0)
        # Naive external contours merge touching clusters into fewer blobs (6 instead of 10)
        self.assertLess(len(naive_contours), expected_count)

        ws = segment_watershed(img, mask, WatershedConfig(dist_thresh_ratio=0.65, min_area_px=80.0))
        self.assertEqual(len(ws.contours), expected_count)
        self.assertEqual(len(ws.metrics), expected_count)

    def test_watershed_on_sample_coins_reference(self) -> None:
        coins_path = REPO_ROOT / "data" / "sample_coins.jpg"
        self.assertTrue(coins_path.exists(), "Standard coin reference image should exist")
        img = cv2.imread(str(coins_path))
        self.assertIsNotNone(img)

        _, _, mask = preprocess_frame(img, PreprocessConfig(use_adaptive=False))
        ws = segment_watershed(img, mask, WatershedConfig(dist_thresh_ratio=0.48, min_area_px=200.0))
        self.assertEqual(len(ws.contours), 8)
        self.assertTrue(all(m.equiv_diameter_px > 80.0 for m in ws.metrics))

    def test_centroid_tracker_preserves_ids_across_frames(self) -> None:
        stream = SyntheticParticleStream(count=5, num_frames=20, seed=11)
        tracker = CentroidTracker(max_disappeared=5, max_distance=60.0)
        prep_cfg = PreprocessConfig(use_adaptive=False)
        ws_cfg = WatershedConfig(dist_thresh_ratio=0.50, min_area_px=60.0)

        first_ids = None
        last_ids = None
        while True:
            ok, frame = stream.read()
            if not ok:
                break
            _, _, mask = preprocess_frame(frame, prep_cfg)
            ws = segment_watershed(frame, mask, ws_cfg)
            tracked = tracker.update(ws.metrics)
            ids = [t.track_id for t in tracked]
            if first_ids is None:
                first_ids = ids
            last_ids = ids

        self.assertEqual(first_ids, [1, 2, 3, 4, 5])
        self.assertEqual(last_ids, [1, 2, 3, 4, 5])
        self.assertEqual(tracker.total_unique_seen, 5)

        # Verify deregistration after sustained disappearance
        for _ in range(7):
            remaining = tracker.update([])
        self.assertEqual(len(remaining), 0)

    def test_week2_cli_touching_and_tracking_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            touch_dir = Path(tmpdir) / "touching"
            proc_touch = subprocess.run(
                [
                    sys.executable,
                    str(SRC_DIR / "week2_demo.py"),
                    "--synthetic-touching",
                    "--headless",
                    "--save-output",
                    str(touch_dir),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("Detected=10", proc_touch.stdout)
            self.assertTrue((touch_dir / "week2_watershed_pipeline.png").exists())
            self.assertTrue((touch_dir / "week2_comparison.png").exists())

            track_dir = Path(tmpdir) / "tracking"
            proc_track = subprocess.run(
                [
                    sys.executable,
                    str(SRC_DIR / "week2_demo.py"),
                    "--synthetic-video",
                    "--headless",
                    "--save-output",
                    str(track_dir),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("LiveCount=6", proc_track.stdout)
            self.assertTrue((track_dir / "week2_realtime_tracking.png").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
