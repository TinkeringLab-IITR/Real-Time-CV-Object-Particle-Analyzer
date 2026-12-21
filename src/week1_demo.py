"""Week 1 demo: webcam/video/image/synthetic capture + preprocessing + contours + visual export."""

import argparse
from typing import Optional
import cv2

from capture import FrameSource
from contours import (
    annotate_contours,
    find_particle_contours,
    format_metrics_table,
    measure_contours,
)
from preprocess import PreprocessConfig, preprocess_frame
from synthetic import generate_synthetic_scene
from visualize import save_pipeline_outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Week 1: OpenCV webcam/video/synthetic capture, preprocessing, and contours."
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Optional path to a video or image file (uses live webcam if omitted).",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run on a reproducible synthetic particle scene (no webcam or image needed).",
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0).")
    parser.add_argument("--adaptive", action="store_true", help="Use adaptive thresholding.")
    parser.add_argument(
        "--light-objects",
        action="store_true",
        help="Detect bright objects on dark background instead of dark on bright.",
    )
    parser.add_argument("--min-area", type=float, default=40.0, help="Min contour area in px.")
    parser.add_argument(
        "--save-output",
        type=str,
        default=None,
        help="Optional directory to save week1_pipeline.png and week1_annotated.png.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without GUI windows and print detected count & table (useful for CI/testing).",
    )
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = unlimited).")
    return parser.parse_args()


def _noop(_value: int) -> None:
    pass


def main() -> int:
    args = parse_args()
    cfg = PreprocessConfig(
        use_adaptive=args.adaptive,
        invert_binary=not args.light_objects,
    )

    synthetic_frame = None
    source: Optional[FrameSource] = None
    if args.synthetic:
        synthetic_frame, _ = generate_synthetic_scene()
    else:
        source = FrameSource(source=args.input, camera_index=args.camera, loop_video=not args.headless)

    window_name = "Week 1 - Contours (q to quit)"
    mask_window = "Week 1 - Binary Mask"

    if not args.headless:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.namedWindow(mask_window, cv2.WINDOW_NORMAL)
        cv2.createTrackbar("Blur", window_name, cfg.blur_kernel, 21, _noop)
        cv2.createTrackbar("Adaptive", window_name, int(cfg.use_adaptive), 1, _noop)
        cv2.createTrackbar("Invert", window_name, int(cfg.invert_binary), 1, _noop)
        cv2.createTrackbar("MinArea", window_name, int(args.min_area), 1000, _noop)

    frame_idx = 0
    saved_outputs = False
    try:
        while True:
            if synthetic_frame is not None:
                ok, frame = True, synthetic_frame.copy()
                is_single_image = True
            else:
                assert source is not None
                ok, frame = source.read()
                is_single_image = source.is_image

            if not ok or frame is None:
                break
            frame_idx += 1

            min_area = args.min_area
            if not args.headless:
                cfg.blur_kernel = max(1, cv2.getTrackbarPos("Blur", window_name))
                cfg.use_adaptive = bool(cv2.getTrackbarPos("Adaptive", window_name))
                cfg.invert_binary = bool(cv2.getTrackbarPos("Invert", window_name))
                min_area = float(max(1, cv2.getTrackbarPos("MinArea", window_name)))

            gray, blurred, mask = preprocess_frame(frame, cfg)
            contours = find_particle_contours(mask, min_area_px=min_area)
            metrics = measure_contours(contours)
            annotated, areas = annotate_contours(frame, contours)

            if args.save_output and not saved_outputs:
                pipeline_path, annotated_path = save_pipeline_outputs(
                    args.save_output, frame, gray, blurred, mask, annotated, metrics
                )
                print(f"Saved pipeline overview: {pipeline_path}")
                print(f"Saved annotated frame:   {annotated_path}")
                saved_outputs = True

            if args.headless:
                print(f"[Frame {frame_idx}] Objects={len(contours)} Areas(px)={[round(a, 1) for a in areas]}")
                print(format_metrics_table(metrics))
                if is_single_image:
                    break
            else:
                cv2.imshow(window_name, annotated)
                cv2.imshow(mask_window, mask)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break

            if args.max_frames > 0 and frame_idx >= args.max_frames:
                break
    finally:
        if source is not None:
            source.release()
        if not args.headless:
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
