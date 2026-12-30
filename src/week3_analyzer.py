"""Week 3 CLI analyzer: reference-object calibration (px -> mm), shape/noise filtering, stats & CSV/JSON export."""

import argparse
from pathlib import Path
from typing import Optional, Tuple
import cv2
import numpy as np

from analytics import (
    FilterConfig,
    compute_statistics,
    export_csv,
    export_json_summary,
    filter_contours_with_stats,
    format_physical_table,
)
from calibration import (
    CalibrationResult,
    calibrate_from_reference_object,
    calibrate_from_scale,
    convert_to_physical_metrics,
)
from capture import FrameSource
from contours import find_particle_contours, measure_contours
from preprocess import PreprocessConfig, preprocess_frame
from synthetic import generate_touching_scene
from visualize import annotate_calibrated_frame, build_week3_analytics_dashboard
from watershed import WatershedConfig, segment_watershed


def analyze_frame_physical(
    bgr_frame: np.ndarray,
    prep_cfg: PreprocessConfig = PreprocessConfig(),
    ws_cfg: WatershedConfig = WatershedConfig(),
    filter_cfg: FilterConfig = FilterConfig(),
    use_watershed: bool = True,
    ref_diameter_mm: float = 28.0,
    ref_id: int = 1,
    manual_px_per_mm: Optional[float] = None,
) -> Tuple[np.ndarray, list, CalibrationResult, object, object]:
    """
    End-to-end Week 3 analysis on a single BGR frame:
      preprocess -> (watershed or contours) -> shape/noise filter -> calibrate (mm) -> stats + overlay.
    """
    _, _, mask = preprocess_frame(bgr_frame, prep_cfg)
    if use_watershed:
        ws_res = segment_watershed(bgr_frame, mask, ws_cfg)
        raw_contours = ws_res.contours
    else:
        raw_contours = find_particle_contours(mask, min_area_px=1.0)

    filter_report = filter_contours_with_stats(raw_contours, bgr_frame.shape[:2], filter_cfg)
    kept_contours = filter_report.kept_contours
    pixel_metrics = measure_contours(kept_contours)

    if manual_px_per_mm is not None and manual_px_per_mm > 0:
        calibration = calibrate_from_scale(manual_px_per_mm)
    elif pixel_metrics:
        calibration = calibrate_from_reference_object(
            pixel_metrics, known_diameter_mm=ref_diameter_mm, reference_id=ref_id
        )
    else:
        calibration = calibrate_from_scale(1.0)

    physical_metrics = convert_to_physical_metrics(kept_contours, pixel_metrics, calibration)
    stats = compute_statistics(physical_metrics)
    overlay = annotate_calibrated_frame(bgr_frame, kept_contours, physical_metrics, calibration, stats)
    return overlay, physical_metrics, calibration, stats, filter_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Week 3: Calibrated real-world particle measurement (mm), filtering, stats & export."
    )
    parser.add_argument("--input", type=str, default=None, help="Path to image or video file (webcam if omitted).")
    parser.add_argument("--synthetic-touching", action="store_true", help="Run on synthetic touching particles.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0).")
    parser.add_argument("--adaptive", action="store_true", help="Use adaptive Gaussian thresholding.")
    parser.add_argument(
        "--robust-lighting",
        action="store_true",
        help="Enable Week 4 background illumination normalization + CLAHE for uneven lighting.",
    )
    parser.add_argument("--light-objects", action="store_true", help="Detect bright objects on dark background.")
    parser.add_argument("--no-watershed", action="store_true", help="Use external contours instead of Watershed.")
    parser.add_argument("--dist-ratio", type=float, default=0.65, help="Watershed distance peak ratio (default: 0.65).")
    parser.add_argument("--ref-mm", type=float, default=28.0, help="Known diameter of reference object in mm (default: 28.0).")
    parser.add_argument("--ref-id", type=int, default=1, help="Detected particle ID to use as scale reference (default: 1 = largest).")
    parser.add_argument("--px-per-mm", type=float, default=None, help="Optional manual scale override (pixels per mm).")
    parser.add_argument("--min-area", type=float, default=80.0, help="Minimum contour area in px^2.")
    parser.add_argument("--max-area", type=float, default=None, help="Optional maximum contour area in px^2.")
    parser.add_argument("--min-circularity", type=float, default=0.45, help="Minimum circularity [0..1] to reject jagged noise.")
    parser.add_argument("--min-solidity", type=float, default=0.70, help="Minimum solidity [0..1] to reject irregular artifacts.")
    parser.add_argument("--exclude-border", action="store_true", help="Exclude particles touching the image border.")
    parser.add_argument("--save-output", type=str, default=None, help="Directory to export dashboard PNG, CSV & JSON summary.")
    parser.add_argument("--headless", action="store_true", help="Run without GUI windows and print stats table.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    prep_cfg = PreprocessConfig(
        blur_kernel=7 if args.robust_lighting else 5,
        use_adaptive=args.adaptive,
        invert_binary=not args.light_objects,
        morph_kernel=5 if args.robust_lighting else 3,
        normalize_illumination=args.robust_lighting,
        illumination_sigma=55.0,
        use_clahe=args.robust_lighting,
        clahe_clip_limit=2.0,
    )
    ws_cfg = WatershedConfig(dist_thresh_ratio=args.dist_ratio, min_area_px=max(10.0, args.min_area * 0.5))
    filter_cfg = FilterConfig(
        min_area_px=args.min_area,
        max_area_px=args.max_area,
        min_circularity=args.min_circularity,
        min_solidity=args.min_solidity,
        exclude_border_touching=args.exclude_border,
    )

    static_frame: Optional[np.ndarray] = None
    source: Optional[FrameSource] = None
    if args.synthetic_touching:
        static_frame, _ = generate_touching_scene()
    else:
        source = FrameSource(source=args.input, camera_index=args.camera, loop_video=not args.headless)

    window_name = "Week 3 - Calibrated Analyzer (q to quit)"
    saved = False

    try:
        while True:
            if static_frame is not None:
                ok, frame = True, static_frame.copy()
                is_single_image = True
            else:
                assert source is not None
                ok, frame = source.read()
                is_single_image = source.is_image

            if not ok or frame is None:
                break

            overlay, physical_metrics, calibration, stats, filter_report = analyze_frame_physical(
                frame,
                prep_cfg=prep_cfg,
                ws_cfg=ws_cfg,
                filter_cfg=filter_cfg,
                use_watershed=not args.no_watershed,
                ref_diameter_mm=args.ref_mm,
                ref_id=args.ref_id,
                manual_px_per_mm=args.px_per_mm,
            )

            if args.save_output and not saved:
                out_dir = Path(args.save_output)
                out_dir.mkdir(parents=True, exist_ok=True)
                dashboard = build_week3_analytics_dashboard(
                    overlay, physical_metrics, calibration, stats, filter_report
                )
                dash_path = out_dir / "week3_analytics_dashboard.png"
                cv2.imwrite(str(dash_path), dashboard)
                csv_path = export_csv(physical_metrics, str(out_dir / "week3_measurements.csv"))
                json_path = export_json_summary(
                    calibration, stats, filter_report, str(out_dir / "week3_summary.json")
                )
                print(f"Saved analytics dashboard: {dash_path}")
                print(f"Saved CSV report:          {csv_path}")
                print(f"Saved JSON summary:        {json_path}")
                saved = True

            if args.headless:
                print(format_physical_table(physical_metrics, calibration, stats))
                if is_single_image:
                    break
            else:
                cv2.imshow(window_name, overlay)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
    finally:
        if source is not None:
            source.release()
        if not args.headless:
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
