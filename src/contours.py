"""Contour extraction, basic particle measurements, and visual overlays for Week 1."""

from dataclasses import dataclass
import math
from typing import List, Tuple
import cv2
import numpy as np


@dataclass
class ParticleMetrics:
    """Basic geometric measurements computed for a single detected contour."""

    particle_id: int
    area_px: float
    equiv_diameter_px: float
    aspect_ratio: float
    bbox: Tuple[int, int, int, int]
    centroid: Tuple[int, int]


def find_particle_contours(
    binary_mask: np.ndarray,
    min_area_px: float = 30.0,
) -> List[np.ndarray]:
    """
    Find outer boundaries of white blobs in a binary mask,
    filtering out small noise regions below `min_area_px`
    and sorting from largest to smallest area.
    """
    contours, _ = cv2.findContours(
        binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    filtered = [c for c in contours if cv2.contourArea(c) >= min_area_px]
    filtered.sort(key=cv2.contourArea, reverse=True)
    return filtered


def measure_contours(contours: List[np.ndarray]) -> List[ParticleMetrics]:
    """Compute area, equivalent circular diameter, aspect ratio, and centroid per contour."""
    metrics: List[ParticleMetrics] = []
    for idx, contour in enumerate(contours, start=1):
        area = float(cv2.contourArea(contour))
        equiv_diam = 2.0 * math.sqrt(area / math.pi) if area > 0 else 0.0
        x, y, w, h = cv2.boundingRect(contour)
        aspect = float(w) / float(h) if h > 0 else 0.0

        moments = cv2.moments(contour)
        if moments["m00"] != 0:
            cx = int(round(moments["m10"] / moments["m00"]))
            cy = int(round(moments["m01"] / moments["m00"]))
        else:
            cx = x + w // 2
            cy = y + h // 2

        metrics.append(
            ParticleMetrics(
                particle_id=idx,
                area_px=area,
                equiv_diameter_px=equiv_diam,
                aspect_ratio=aspect,
                bbox=(x, y, w, h),
                centroid=(cx, cy),
            )
        )
    return metrics


def annotate_contours(
    bgr_frame: np.ndarray,
    contours: List[np.ndarray],
) -> Tuple[np.ndarray, List[float]]:
    """
    Draw contour outlines, bounding boxes, centroids, and readable ID/diameter tags
    on a copy of the frame. Returns (annotated_image, list_of_pixel_areas).
    """
    annotated = bgr_frame.copy()
    metrics = measure_contours(contours)
    areas_px = [m.area_px for m in metrics]

    for contour, m in zip(contours, metrics):
        x, y, w, h = m.bbox
        cx, cy = m.centroid

        cv2.drawContours(annotated, [contour], -1, (0, 200, 75), 2, cv2.LINE_AA)
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (235, 160, 0), 1)
        cv2.circle(annotated, (cx, cy), 3, (0, 70, 230), -1, cv2.LINE_AA)

        label = f"#{m.particle_id} d={m.equiv_diameter_px:.0f}px"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        label_y = max(th + 8, y - 4)
        label_x = min(max(4, x), max(4, annotated.shape[1] - tw - 10))
        cv2.rectangle(
            annotated,
            (label_x - 2, label_y - th - 4),
            (label_x + tw + 4, label_y + baseline),
            (24, 24, 24),
            cv2.FILLED,
        )
        cv2.putText(
            annotated,
            label,
            (label_x + 1, label_y - 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    mean_diam = (
        sum(m.equiv_diameter_px for m in metrics) / len(metrics) if metrics else 0.0
    )
    hud_text = f"Objects: {len(metrics)}  |  Mean diam: {mean_diam:.1f} px"
    (hw, hh), _ = cv2.getTextSize(hud_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(annotated, (8, 8), (24 + hw, 24 + hh), (20, 20, 20), cv2.FILLED)
    cv2.putText(
        annotated,
        hud_text,
        (16, 17 + hh),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return annotated, areas_px


def format_metrics_table(metrics: List[ParticleMetrics]) -> str:
    """Format particle measurements into a clean aligned console table."""
    if not metrics:
        return "No objects detected above minimum area."

    header = (
        f"{'ID':>4} | {'Area (px^2)':>12} | {'Equiv Diam (px)':>15} | "
        f"{'Aspect Ratio':>12} | {'Center (x, y)':>14}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for m in metrics:
        center_str = f"({m.centroid[0]}, {m.centroid[1]})"
        lines.append(
            f"{'#' + str(m.particle_id):>4} | {m.area_px:12.1f} | "
            f"{m.equiv_diameter_px:15.2f} | {m.aspect_ratio:12.2f} | {center_str:>14}"
        )

    mean_area = sum(m.area_px for m in metrics) / len(metrics)
    mean_diam = sum(m.equiv_diameter_px for m in metrics) / len(metrics)
    lines.append(sep)
    lines.append(
        f"Summary: count={len(metrics)}, mean_area={mean_area:.1f} px^2, "
        f"mean_equiv_diam={mean_diam:.2f} px"
    )
    return "\n".join(lines)
