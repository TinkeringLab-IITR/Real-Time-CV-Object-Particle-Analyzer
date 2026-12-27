"""Week 3: Reference-object scale calibration and pixel-to-millimeter physical measurements."""

from dataclasses import dataclass
import math
from typing import List, Tuple
import cv2
import numpy as np

from contours import ParticleMetrics


@dataclass
class CalibrationResult:
    """Scale calibration converting image pixels to real-world millimeters."""

    pixels_per_mm: float
    mm_per_pixel: float
    reference_id: int
    reference_known_mm: float
    reference_diameter_px: float
    method: str = "reference_object"


@dataclass
class PhysicalParticleMetrics:
    """Calibrated physical and shape measurements for a single detected particle."""

    particle_id: int
    is_reference: bool
    area_px: float
    area_mm2: float
    equiv_diameter_px: float
    equiv_diameter_mm: float
    perimeter_mm: float
    circularity: float
    solidity: float
    aspect_ratio: float
    size_class: str
    bbox: Tuple[int, int, int, int]
    centroid: Tuple[int, int]


def calibrate_from_reference_object(
    metrics: List[ParticleMetrics],
    known_diameter_mm: float = 28.0,
    reference_id: int = 1,
) -> CalibrationResult:
    """
    Compute pixel-to-millimeter scale using a detected reference object
    of known diameter (defaults to particle #1, the largest object).
    """
    if known_diameter_mm <= 0:
        raise ValueError("known_diameter_mm must be positive")
    if not metrics:
        raise ValueError("Cannot calibrate: no detected objects available")

    ref_obj = next((m for m in metrics if m.particle_id == reference_id), metrics[0])
    if ref_obj.equiv_diameter_px <= 0:
        raise ValueError("Reference object has zero diameter")

    px_per_mm = ref_obj.equiv_diameter_px / float(known_diameter_mm)
    return CalibrationResult(
        pixels_per_mm=px_per_mm,
        mm_per_pixel=1.0 / px_per_mm,
        reference_id=ref_obj.particle_id,
        reference_known_mm=float(known_diameter_mm),
        reference_diameter_px=ref_obj.equiv_diameter_px,
        method="reference_object",
    )


def calibrate_from_scale(pixels_per_mm: float) -> CalibrationResult:
    """Create a manual calibration directly from a known pixels-per-mm scale factor."""
    if pixels_per_mm <= 0:
        raise ValueError("pixels_per_mm must be positive")
    return CalibrationResult(
        pixels_per_mm=float(pixels_per_mm),
        mm_per_pixel=1.0 / float(pixels_per_mm),
        reference_id=0,
        reference_known_mm=0.0,
        reference_diameter_px=0.0,
        method="manual_scale",
    )


def _classify_size(diam_mm: float, p33: float, p67: float) -> str:
    if diam_mm <= p33:
        return "Small"
    if diam_mm <= p67:
        return "Medium"
    return "Large"


def convert_to_physical_metrics(
    contours: List[np.ndarray],
    pixel_metrics: List[ParticleMetrics],
    calibration: CalibrationResult,
) -> List[PhysicalParticleMetrics]:
    """
    Convert pixel-space contours & metrics into real-world mm / mm^2 units
    along with circularity, solidity, and Small/Medium/Large size classes.
    """
    if not contours or not pixel_metrics:
        return []

    mm_per_px = calibration.mm_per_pixel
    mm2_per_px2 = mm_per_px * mm_per_px

    raw_diams_mm = [m.equiv_diameter_px * mm_per_px for m in pixel_metrics]
    if len(raw_diams_mm) >= 3:
        p33, p67 = float(np.percentile(raw_diams_mm, 33.3)), float(np.percentile(raw_diams_mm, 66.7))
    else:
        mid = float(np.mean(raw_diams_mm))
        p33, p67 = mid * 0.9, mid * 1.1

    results: List[PhysicalParticleMetrics] = []
    for contour, m in zip(contours, pixel_metrics):
        perim_px = float(cv2.arcLength(contour, True))
        perim_mm = perim_px * mm_per_px
        area_mm2 = m.area_px * mm2_per_px2
        diam_mm = m.equiv_diameter_px * mm_per_px

        circularity = (
            min(1.0, (4.0 * math.pi * m.area_px) / (perim_px * perim_px))
            if perim_px > 1e-6
            else 0.0
        )
        hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
        solidity = min(1.0, m.area_px / hull_area) if hull_area > 1e-6 else 0.0

        results.append(
            PhysicalParticleMetrics(
                particle_id=m.particle_id,
                is_reference=(m.particle_id == calibration.reference_id),
                area_px=m.area_px,
                area_mm2=area_mm2,
                equiv_diameter_px=m.equiv_diameter_px,
                equiv_diameter_mm=diam_mm,
                perimeter_mm=perim_mm,
                circularity=circularity,
                solidity=solidity,
                aspect_ratio=m.aspect_ratio,
                size_class=_classify_size(diam_mm, p33, p67),
                bbox=m.bbox,
                centroid=m.centroid,
            )
        )

    return results
