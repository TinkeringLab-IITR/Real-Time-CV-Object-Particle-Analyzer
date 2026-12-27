"""Week 2 demo: real-time detection, Watershed touching-particle separation, and centroid tracking."""

import argparse
from pathlib import Path
import time
from typing import List, Optional, Tuple
import cv2
import numpy as np

from capture import FrameSource
from contours import (
    annotate_contours,
    find_particle_contours,
    format_metrics_table,
    measure_contours,
)
from preprocess import PreprocessConfig, preprocess_frame
from synthetic import SyntheticParticleStream, generate_touching_scene
from tracker import CentroidTracker, annotate_tracked_frame
from visualize import (
    build_touching_comparison,
    build_tracking_storyboard,
    build_watershed_grid,
)
from watershed import WatershedConfig, segment_watershed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Week 2: Real-time object/particle detection, Watershed separation, and tracking."
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Optional path to a video or image file (uses live webcam if omitted).",
    )
    parser.add_argument(
        "--synthetic-touching",
        action="store_true",
        help="Run on a synthetic touching-particle scene to compare contours vs Watershed.",
    )
    parser.add_argument(
        "--synthetic-video",
        action="store_true",
        help="Run real-time centroid tracking on an animated synthetic particle stream.",
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0).")
    parser.add_argument("--adaptive", action="store_true", help="Use adaptive thresholding.")
    parser.add_argument(
        "--light-objects",
        action="store_true",
        help="Detect bright objects on dark background instead of dark on bright.",
    )
    parser.add_argument(
        "--no-watershed",
        action="store_true",
        help="Disable Watershed separation and use standard external contours.",
    )
    parser.add_argument(
        "--dist-ratio",
        type=float,
        default=0.65,
        help="Distance transform peak ratio for Watershed sure-foreground markers (default: 0.65).",
    )
    parser.add_argument("--min-area", type=float, default=40.0, help="Min contour area in px.")
    parser.add_argument("--no-trails", action="store_true", help="Disable motion trail drawing.")
    parser.add_argument(
        "--save-output",
        type=str,
        default=None,
        help="Optional directory to save Week 2 visual outputs.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without GUI windows and print counts/metrics (useful for CI/testing).",
    )
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = unlimited).")
    return parser.parse_args()


def _noop(_value: int) -> None:
    pass


def main() -> int:
    args = parse_args()
    prep_cfg = PreprocessConfig(
        use_adaptive=args.adaptive,
        invert_binary=not args.light_objects,
    )
    ws_cfg = WatershedConfig(
        dist_thresh_ratio=args.dist_ratio,
        min_area_px=args.min_area,
    )

    static_frame: Optional[np.ndarray] = None
    stream: Optional[SyntheticParticleStream] = None
    source: Optional[FrameSource] = None

    if args.synthetic_touching:
        static_frame, _ = generate_touching_scene()
    elif args.synthetic_video:
        total_frames = args.max_frames if args.max_frames > 0 else 45
        stream = SyntheticParticleStream(num_frames=total_frames)
    else:
        source = FrameSource(source=args.input, camera_index=args.camera, loop_video=not args.headless)

    tracker = CentroidTracker(max_disappeared=12, max_distance=85.0, trail_length=25)
    window_name = "Week 2 - Real-Time Tracker & Watershed (q to quit)"

    if not args.headless:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.createTrackbar("DistPct", window_name, int(round(ws_cfg.dist_thresh_ratio * 100)), 85, _noop)
        cv2.createTrackbar("Blur", window_name, prep_cfg.blur_kernel, 21, _noop)
        cv2.createTrackbar("MinArea", window_name, int(args.min_area), 1000, _noop)
        cv2.createTrackbar("Watershed", window_name, int(not args.no_watershed), 1, _noop)
        cv2.createTrackbar("Trails", window_name, int(not args.no_trails), 1, _noop)

    frame_idx = 0
    saved_static = False
    storyboard_frames: List[Tuple[str, np.ndarray]] = []
    storyboard_targets = {1, 20, 40}
    prev_time = time.perf_counter()
    ema_fps = 0.0

    try:
        while True:
            if static_frame is not None:
                ok, frame = True, static_frame.copy()
                is_single_image = True
            elif stream is not None:
                ok, frame = stream.read()
                is_single_image = False
            else:
                assert source is not None
                ok, frame = source.read()
                is_single_image = source.is_image

            if not ok or frame is None:
                break
            frame_idx += 1

            use_watershed = not args.no_watershed
            show_trails = not args.no_trails
            if not args.headless:
                ws_cfg.dist_thresh_ratio = max(0.20, cv2.getTrackbarPos("DistPct", window_name) / 100.0)
                prep_cfg.blur_kernel = max(1, cv2.getTrackbarPos("Blur", window_name))
                ws_cfg.min_area_px = float(max(1, cv2.getTrackbarPos("MinArea", window_name)))
                use_watershed = bool(cv2.getTrackbarPos("Watershed", window_name))
                show_trails = bool(cv2.getTrackbarPos("Trails", window_name))

            _, _, mask = preprocess_frame(frame, prep_cfg)
            naive_contours = find_particle_contours(mask, min_area_px=ws_cfg.min_area_px)

            ws_result = None
            if use_watershed:
                ws_result = segment_watershed(frame, mask, ws_cfg)
                contours = ws_result.contours
                metrics = ws_result.metrics
            else:
                contours = naive_contours
                metrics = measure_contours(contours)

            now = time.perf_counter()
            dt = max(1e-6, now - prev_time)
            prev_time = now
            inst_fps = 1.0 / dt
            ema_fps = inst_fps if frame_idx == 1 else (0.85 * ema_fps + 0.15 * inst_fps)

            tracked = tracker.update(metrics)
            mode_label = "Watershed" if use_watershed else "Contours"

            if is_single_image:
                annotated, _ = annotate_contours(frame, contours)
            else:
                annotated = annotate_tracked_frame(
                    frame,
                    tracked,
                    contours,
                    fps=ema_fps,
                    total_seen=tracker.total_unique_seen,
                    mode_label=mode_label,
                    show_trails=show_trails,
                )

            if args.save_output and is_single_image and ws_result is not None and not saved_static:
                out_dir = Path(args.save_output)
                out_dir.mkdir(parents=True, exist_ok=True)
                grid = build_watershed_grid(
                    frame,
                    ws_result.filled_mask,
                    ws_result.dist_transform,
                    ws_result.sure_fg,
                    ws_result.markers,
                    annotated,
                    metrics,
                )
                grid_path = out_dir / "week2_watershed_pipeline.png"
                cv2.imwrite(str(grid_path), grid)
                print(f"Saved Watershed pipeline: {grid_path}")

                naive_annotated, _ = annotate_contours(frame, naive_contours)
                comparison = build_touching_comparison(
                    naive_annotated,
                    len(naive_contours),
                    ws_result.dist_transform,
                    ws_result.sure_fg,
                    annotated,
                    len(contours),
                )
                comp_path = out_dir / "week2_comparison.png"
                cv2.imwrite(str(comp_path), comparison)
                print(f"Saved Contour vs Watershed comparison: {comp_path}")
                saved_static = True

            if args.save_output and not is_single_image and frame_idx in storyboard_targets:
                storyboard_frames.append(
                    (f"Frame {frame_idx} (Live={len(tracked)}, Unique={tracker.total_unique_seen})", annotated.copy())
                )

            if args.headless:
                if is_single_image:
                    print(
                        f"[Static] Mode={mode_label} NaiveContours={len(naive_contours)} "
                        f"Detected={len(contours)}"
                    )
                    print(format_metrics_table(metrics))
                    break
                elif frame_idx in (1, 15, 30, 45) or (args.max_frames > 0 and frame_idx == args.max_frames):
                    ids = [o.track_id for o in tracked]
                    print(
                        f"[Frame {frame_idx:02d}] LiveCount={len(tracked)} "
                        f"UniqueSeen={tracker.total_unique_seen} IDs={ids} FPS={ema_fps:.1f}"
                    )
            else:
                cv2.imshow(window_name, annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break

            if args.max_frames > 0 and frame_idx >= args.max_frames:
                break

        if args.save_output and storyboard_frames:
            out_dir = Path(args.save_output)
            out_dir.mkdir(parents=True, exist_ok=True)
            board = build_tracking_storyboard(storyboard_frames)
            board_path = out_dir / "week2_realtime_tracking.png"
            cv2.imwrite(str(board_path), board)
            print(f"Saved real-time tracking storyboard: {board_path}")
    finally:
        if source is not None:
            source.release()
        if stream is not None:
            stream.release()
        if not args.headless:
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
