"""OpenCV contour-based object and particle detection (Week 1 baseline)."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.preprocess import PreprocessConfig, preprocess_image
from src.synthetic import generate_synthetic_particles


@dataclass
class ParticleDetection:
    """Measurements for a single detected contour."""

    particle_id: int
    area_px: float
    perimeter_px: float
    bbox: Tuple[int, int, int, int]
    centroid: Tuple[float, float]
    contour: np.ndarray


def _touches_border(bbox: Tuple[int, int, int, int], width: int, height: int) -> bool:
    x, y, w, h = bbox
    return x <= 0 or y <= 0 or (x + w) >= width or (y + h) >= height


def detect_contours(
    mask: np.ndarray,
    min_area_px: float = 25.0,
    max_area_px: Optional[float] = None,
    exclude_borders: bool = False,
) -> List[ParticleDetection]:
    """Find external contours in a binary mask and return filtered detections."""
    if mask is None or mask.size == 0:
        raise ValueError("Binary mask is empty or None.")

    height, width = mask.shape[:2]
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Sort top-to-bottom, left-to-right so particle IDs stay deterministic.
    contours = sorted(contours, key=lambda c: (cv2.boundingRect(c)[1], cv2.boundingRect(c)[0]))

    detections: List[ParticleDetection] = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area_px:
            continue
        if max_area_px is not None and area > max_area_px:
            continue

        bbox = cv2.boundingRect(cnt)
        if exclude_borders and _touches_border(bbox, width, height):
            continue

        perimeter = float(cv2.arcLength(cnt, closed=True))
        moments = cv2.moments(cnt)
        if moments["m00"] > 0:
            cx = moments["m10"] / moments["m00"]
            cy = moments["m01"] / moments["m00"]
        else:
            x, y, w, h = bbox
            cx = x + w / 2.0
            cy = y + h / 2.0

        detections.append(
            ParticleDetection(
                particle_id=len(detections) + 1,
                area_px=area,
                perimeter_px=perimeter,
                bbox=bbox,
                centroid=(cx, cy),
                contour=cnt,
            )
        )

    return detections


def draw_detections(
    image: np.ndarray,
    detections: List[ParticleDetection],
    draw_boxes: bool = True,
    draw_contours: bool = True,
    show_area: bool = True,
) -> np.ndarray:
    """Draw bounding boxes, contours, and pixel areas onto a copy of the image."""
    if image.ndim == 2:
        annotated = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        annotated = image.copy()

    for det in detections:
        x, y, w, h = det.bbox
        if draw_contours:
            cv2.drawContours(annotated, [det.contour], -1, (0, 255, 0), 2)
        if draw_boxes:
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (255, 160, 0), 1)

        label = f"#{det.particle_id}"
        if show_area:
            label = f"{label}: {int(round(det.area_px))}px"
        text_y = max(y - 6, 15)
        cv2.putText(
            annotated,
            label,
            (x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 220, 255),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        annotated,
        f"Count: {len(detections)}",
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    return annotated


def analyze_image(
    image: np.ndarray,
    preprocess_config: Optional[PreprocessConfig] = None,
    min_area_px: float = 25.0,
    max_area_px: Optional[float] = None,
    exclude_borders: bool = False,
) -> Tuple[List[ParticleDetection], np.ndarray, np.ndarray]:
    """Preprocess an image, detect contours, and render annotations."""
    _, mask = preprocess_image(image, preprocess_config)
    detections = detect_contours(
        mask,
        min_area_px=min_area_px,
        max_area_px=max_area_px,
        exclude_borders=exclude_borders,
    )
    annotated = draw_detections(image, detections)
    return detections, mask, annotated


def main() -> None:
    parser = argparse.ArgumentParser(description="Week 1 OpenCV contour particle counter.")
    parser.add_argument("--image", type=Path, help="Path to an input image.")
    parser.add_argument("--demo", action="store_true", help="Run on a generated synthetic image.")
    parser.add_argument(
        "--method",
        choices=("otsu", "adaptive"),
        default="otsu",
        help="Thresholding method.",
    )
    parser.add_argument("--invert", action="store_true", help="Set if particles are darker than background.")
    parser.add_argument("--min-area", type=float, default=25.0, help="Minimum contour area in pixels.")
    parser.add_argument("--exclude-borders", action="store_true", help="Ignore particles touching image borders.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/week1_annotated.png"),
        help="Path to save the annotated output image.",
    )
    args = parser.parse_args()

    if args.demo or args.image is None:
        image, _ = generate_synthetic_particles(dark_on_light=args.invert)
        source_label = "synthetic demo"
    else:
        image = cv2.imread(str(args.image))
        if image is None:
            raise FileNotFoundError(f"Could not read image: {args.image}")
        source_label = str(args.image)

    cfg = PreprocessConfig(threshold_method=args.method, invert=args.invert)
    detections, _, annotated = analyze_image(
        image,
        preprocess_config=cfg,
        min_area_px=args.min_area,
        exclude_borders=args.exclude_borders,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), annotated)

    print(f"Analyzed {source_label} -> detected {len(detections)} particle(s)")
    for det in detections:
        print(f"  ID #{det.particle_id}: area={det.area_px:.1f} px, bbox={det.bbox}")
    print(f"Saved annotated image to: {args.output}")


if __name__ == "__main__":
    main()

