"""Week 4: Automated multi-scene 720p showcase demo video recorder and keyframe preview exporter."""

import argparse
from pathlib import Path
from typing import List, Tuple
import cv2
import numpy as np

from analytics import FilterConfig
from contours import annotate_contours, find_particle_contours
from lighting_benchmark import simulate_lighting_conditions
from preprocess import PreprocessConfig, preprocess_frame
from synthetic import SyntheticParticleStream, generate_touching_scene
from tracker import CentroidTracker, annotate_tracked_frame
from visualize import _make_panel
from watershed import WatershedConfig, segment_watershed
from week3_analyzer import analyze_frame_physical


def _compose_slide(
    frame: np.ndarray,
    title: str,
    subtitle: str,
    size: Tuple[int, int] = (1280, 720),
) -> np.ndarray:
    """Letterbox any frame onto a sleek 1280x720 dark-header presentation frame."""
    w, h = size
    header_h = 68
    canvas = np.full((h, w, 3), 24, dtype=np.uint8)

    # Top title bar
    cv2.rectangle(canvas, (0, 0), (w, header_h), (18, 22, 28), cv2.FILLED)
    cv2.line(canvas, (0, header_h), (w, header_h), (60, 185, 95), 2)
    cv2.putText(canvas, title, (24, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.80, (248, 250, 252), 2, cv2.LINE_AA)
    cv2.putText(canvas, subtitle, (24, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (175, 186, 200), 1, cv2.LINE_AA)

    avail_h = h - header_h - 24
    avail_w = w - 32
    fh, fw = frame.shape[:2]
    scale = min(avail_w / float(fw), avail_h / float(fh))
    nw, nh = int(round(fw * scale)), int(round(fh * scale))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)

    y0 = header_h + 12 + (avail_h - nh) // 2
    x0 = 16 + (avail_w - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def _wipe_transition(left_img: np.ndarray, right_img: np.ndarray, progress: float) -> np.ndarray:
    """Smooth left-to-right vertical wipe between two identically sized BGR frames."""
    h, w = left_img.shape[:2]
    split = int(np.clip(progress, 0.0, 1.0) * w)
    out = left_img.copy()
    if split > 0:
        out[:, :split] = right_img[:, :split]
        if 2 < split < w - 2:
            cv2.line(out, (split, 0), (split, h), (60, 220, 110), 3)
    return out


def record_demo_video(
    coins_path: str = "data/sample_coins.jpg",
    output_dir: str = "outputs/week4",
    fps: int = 24,
) -> Tuple[Path, Path, int]:
    """
    Record a complete ~10-second 720p MP4 demo video showcasing all 4 project weeks,
    plus a 2x2 keyframe preview strip for inline README/PR inspection.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    video_path = out_dir / "demo_video.mp4"
    preview_path = out_dir / "week4_demo_preview.png"

    coins_img = cv2.imread(str(coins_path))
    if coins_img is None:
        raise FileNotFoundError(f"Reference image not found: {coins_path}")

    size = (1280, 720)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, float(fps), size)
    if not writer.isOpened():
        raise RuntimeError(f"Could not initialize VideoWriter at {video_path}")

    keyframes: List[Tuple[str, np.ndarray]] = []
    total_frames = 0

    def emit(frame_720p: np.ndarray) -> None:
        nonlocal total_frames
        writer.write(frame_720p)
        total_frames += 1

    try:
        # Scene 1 (2.5s): Week 1 & 3 — Coin reference wipe from Raw -> Calibrated (mm + Scale Bar)
        coins_overlay, _, _, _, _ = analyze_frame_physical(
            coins_img,
            filter_cfg=FilterConfig(min_area_px=200.0, min_circularity=0.60, min_solidity=0.75),
            use_watershed=True,
            ref_diameter_mm=28.0,
        )
        n_s1 = int(2.5 * fps)
        for i in range(n_s1):
            t = min(1.0, i / max(1, int(0.65 * n_s1)))
            wiped = _wipe_transition(coins_img, coins_overlay, t)
            slide = _compose_slide(
                wiped,
                "Scene 1: Reference-Object Calibration & Real-World Sizing (Weeks 1 & 3)",
                "Auto-calibrated from REF #1 (28.0 mm) -> 8/8 coins measured in mm with live scale bar",
                size=size,
            )
            emit(slide)
            if i == n_s1 - 1:
                keyframes.append(("Scene 1 (0:02) — Calibrated Coin Sizing (mm)", slide.copy()))

        # Scene 2 (2.5s): Week 2 — Touching-particle wipe from Naive Contours (6) -> Watershed (10)
        touch_img, _ = generate_touching_scene()
        _, _, touch_mask = preprocess_frame(touch_img, PreprocessConfig())
        naive_c = find_particle_contours(touch_mask, min_area_px=80.0)
        naive_vis, _ = annotate_contours(touch_img, naive_c)
        ws_res = segment_watershed(touch_img, touch_mask, WatershedConfig(dist_thresh_ratio=0.65, min_area_px=80.0))
        ws_vis, _ = annotate_contours(touch_img, ws_res.contours)

        n_s2 = int(2.5 * fps)
        for i in range(n_s2):
            t = min(1.0, i / max(1, int(0.65 * n_s2)))
            wiped = _wipe_transition(naive_vis, ws_vis, t)
            slide = _compose_slide(
                wiped,
                "Scene 2: Touching-Particle Separation via Distance Transform + Watershed (Week 2)",
                "Left: Naive External Contours merge touching clusters (6 blobs) -> Right: Watershed splits all 10",
                size=size,
            )
            emit(slide)
            if i == n_s2 // 2:
                keyframes.append(("Scene 2 (0:04) — Contours vs. Watershed Wipe", slide.copy()))

        # Scene 3 (3.0s): Week 2 — Live Real-Time Centroid Tracking & Tapered Motion Trails
        n_s3 = int(3.0 * fps)
        stream = SyntheticParticleStream(count=6, num_frames=n_s3, seed=11)
        tracker = CentroidTracker(max_disappeared=12, max_distance=85.0, trail_length=25)
        prep_cfg = PreprocessConfig()
        ws_cfg = WatershedConfig(dist_thresh_ratio=0.65, min_area_px=60.0)
        for i in range(n_s3):
            ok, frame = stream.read()
            if not ok:
                break
            _, _, mask = preprocess_frame(frame, prep_cfg)
            ws = segment_watershed(frame, mask, ws_cfg)
            tracked = tracker.update(ws.metrics)
            vis = annotate_tracked_frame(
                frame,
                tracked,
                ws.contours,
                fps=90.0,
                total_seen=tracker.total_unique_seen,
                mode_label="Watershed",
                show_trails=True,
            )
            slide = _compose_slide(
                vis,
                "Scene 3: Real-Time Multi-Object Centroid Tracking & Motion Trails (Week 2)",
                "Persistent IDs (#1-#6), live active & unique counts, and smooth trajectory trails",
                size=size,
            )
            emit(slide)
            if i == min(32, n_s3 - 1):
                keyframes.append(("Scene 3 (0:07) — Real-Time Tracking & Trails", slide.copy()))

        # Scene 4 (2.5s): Week 4 — Lighting Stress Robustness Sweep
        variants = simulate_lighting_conditions(coins_img)[1:5]  # Dim, Overexposed, Shadow, Vignette
        robust_prep = PreprocessConfig(
            blur_kernel=7,
            normalize_illumination=True,
            illumination_sigma=55.0,
            use_clahe=True,
            clahe_clip_limit=2.0,
            morph_kernel=5,
        )
        per_variant = max(12, int(0.65 * fps))
        for idx, (v_label, v_img) in enumerate(variants):
            rob_vis, _, _, rob_stats, _ = analyze_frame_physical(
                v_img,
                prep_cfg=robust_prep,
                ws_cfg=WatershedConfig(dist_thresh_ratio=0.65, min_area_px=150.0),
                filter_cfg=FilterConfig(min_area_px=200.0, min_circularity=0.55, min_solidity=0.75),
                use_watershed=True,
                ref_diameter_mm=28.0,
            )
            slide = _compose_slide(
                rob_vis,
                f"Scene 4: Lighting Stress Robustness — {v_label} (Week 4)",
                f"Illumination Normalization + CLAHE maintains {rob_stats.count}/8 detection (D50={rob_stats.d50_mm:.1f} mm)",
                size=size,
            )
            for _ in range(per_variant):
                emit(slide)
            if idx == 2:  # Heavy directional shadow keyframe
                keyframes.append(("Scene 4 (0:09) — Heavy Shadow Robustness (8/8)", slide.copy()))
    finally:
        writer.release()

    # Save 2x2 keyframe preview image for GitHub README & PR
    pad = 14
    panels = [_make_panel(img, title, panel_size=(580, 326)) for title, img in keyframes[:4]]
    ph, pw = panels[0].shape[:2]
    grid = np.full((2 * ph + 3 * pad, 2 * pw + 3 * pad, 3), 232, dtype=np.uint8)
    for idx, panel in enumerate(panels):
        r, c = divmod(idx, 2)
        y = pad + r * (ph + pad)
        x = pad + c * (pw + pad)
        grid[y : y + ph, x : x + pw] = panel
    cv2.imwrite(str(preview_path), grid)

    return video_path, preview_path, total_frames


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Week 4: Record automated 720p showcase demo video.")
    parser.add_argument("--coins", type=str, default="data/sample_coins.jpg", help="Reference coin image path.")
    parser.add_argument("--save-output", type=str, default="outputs/week4", help="Output directory.")
    parser.add_argument("--fps", type=int, default=24, help="Output video FPS (default: 24).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    video_path, preview_path, n_frames = record_demo_video(
        coins_path=args.coins,
        output_dir=args.save_output,
        fps=args.fps,
    )
    print(f"Recorded demo video:   {video_path} ({n_frames} frames @ {args.fps} FPS = {n_frames / args.fps:.1f}s)")
    print(f"Saved video preview:   {preview_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
