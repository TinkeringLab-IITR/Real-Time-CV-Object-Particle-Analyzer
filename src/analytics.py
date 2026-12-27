"""Week 3: Shape/noise filtering, particle size distribution statistics (D10/D50/D90), and CSV/JSON export."""

import csv
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from calibration import CalibrationResult, PhysicalParticleMetrics


@dataclass
class FilterConfig:
    """Multi-stage noise and artifact rejection thresholds."""

    min_area_px: float = 40.0
    max_area_px: Optional[float] = None
    min_circularity: float = 0.0
    min_solidity: float = 0.0
    exclude_border_touching: bool = False
    border_margin_px: int = 2


@dataclass
class FilterReport:
    """Breakdown of accepted vs. rejected contours by filter reason."""

    kept_contours: List[np.ndarray]
    total_input: int
    rejected_count: int
    reasons: Dict[str, int] = field(default_factory=dict)


@dataclass
class ParticleStatistics:
    """Statistical summary of calibrated particle sizes and shapes."""

    count: int
    mean_diam_mm: float
    std_diam_mm: float
    min_diam_mm: float
    max_diam_mm: float
    d10_mm: float
    d50_mm: float
    d90_mm: float
    mean_area_mm2: float
    total_area_mm2: float
    mean_circularity: float
    mean_solidity: float
    size_buckets: Dict[str, int]


def filter_contours_with_stats(
    contours: List[np.ndarray],
    image_shape: Tuple[int, int],
    config: FilterConfig = FilterConfig(),
) -> FilterReport:
    """
    Filter contours by area range, circularity, solidity, and optional image-border exclusion.
    Returns kept contours (sorted largest-to-smallest) plus per-reason rejection counts.
    """
    h, w = image_shape[:2]
    kept: List[np.ndarray] = []
    reasons: Dict[str, int] = {
        "too_small": 0,
        "too_large": 0,
        "low_circularity": 0,
        "low_solidity": 0,
        "border_touching": 0,
    }

    for c in contours:
        area = float(cv2.contourArea(c))
        if area < config.min_area_px:
            reasons["too_small"] += 1
            continue
        if config.max_area_px is not None and area > config.max_area_px:
            reasons["too_large"] += 1
            continue

        if config.exclude_border_touching:
            x, y, bw, bh = cv2.boundingRect(c)
            m = config.border_margin_px
            if x <= m or y <= m or (x + bw) >= (w - m) or (y + bh) >= (h - m):
                reasons["border_touching"] += 1
                continue

        if config.min_circularity > 0.0:
            perim = float(cv2.arcLength(c, True))
            circ = (4.0 * math.pi * area) / (perim * perim) if perim > 1e-6 else 0.0
            if circ < config.min_circularity:
                reasons["low_circularity"] += 1
                continue

        if config.min_solidity > 0.0:
            hull_area = float(cv2.contourArea(cv2.convexHull(c)))
            sol = area / hull_area if hull_area > 1e-6 else 0.0
            if sol < config.min_solidity:
                reasons["low_solidity"] += 1
                continue

        kept.append(c)

    kept.sort(key=cv2.contourArea, reverse=True)
    return FilterReport(
        kept_contours=kept,
        total_input=len(contours),
        rejected_count=len(contours) - len(kept),
        reasons=reasons,
    )


def compute_statistics(metrics: List[PhysicalParticleMetrics]) -> ParticleStatistics:
    """Compute particle size distribution stats including industrial D10 / D50 / D90 percentiles."""
    if not metrics:
        return ParticleStatistics(
            count=0,
            mean_diam_mm=0.0,
            std_diam_mm=0.0,
            min_diam_mm=0.0,
            max_diam_mm=0.0,
            d10_mm=0.0,
            d50_mm=0.0,
            d90_mm=0.0,
            mean_area_mm2=0.0,
            total_area_mm2=0.0,
            mean_circularity=0.0,
            mean_solidity=0.0,
            size_buckets={"Small": 0, "Medium": 0, "Large": 0},
        )

    diams = np.array([m.equiv_diameter_mm for m in metrics], dtype=np.float64)
    areas = np.array([m.area_mm2 for m in metrics], dtype=np.float64)
    circs = np.array([m.circularity for m in metrics], dtype=np.float64)
    sols = np.array([m.solidity for m in metrics], dtype=np.float64)

    buckets = {"Small": 0, "Medium": 0, "Large": 0}
    for m in metrics:
        buckets[m.size_class] = buckets.get(m.size_class, 0) + 1

    return ParticleStatistics(
        count=len(metrics),
        mean_diam_mm=float(np.mean(diams)),
        std_diam_mm=float(np.std(diams)),
        min_diam_mm=float(np.min(diams)),
        max_diam_mm=float(np.max(diams)),
        d10_mm=float(np.percentile(diams, 10)),
        d50_mm=float(np.percentile(diams, 50)),
        d90_mm=float(np.percentile(diams, 90)),
        mean_area_mm2=float(np.mean(areas)),
        total_area_mm2=float(np.sum(areas)),
        mean_circularity=float(np.mean(circs)),
        mean_solidity=float(np.mean(sols)),
        size_buckets=buckets,
    )


def export_csv(metrics: List[PhysicalParticleMetrics], csv_path: str) -> Path:
    """Export per-particle calibrated measurements to a structured CSV file."""
    out = Path(csv_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "particle_id",
        "is_reference",
        "size_class",
        "area_px",
        "area_mm2",
        "equiv_diameter_px",
        "equiv_diameter_mm",
        "perimeter_mm",
        "circularity",
        "solidity",
        "aspect_ratio",
        "center_x",
        "center_y",
    ]
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for m in metrics:
            writer.writerow(
                {
                    "particle_id": m.particle_id,
                    "is_reference": m.is_reference,
                    "size_class": m.size_class,
                    "area_px": round(m.area_px, 2),
                    "area_mm2": round(m.area_mm2, 2),
                    "equiv_diameter_px": round(m.equiv_diameter_px, 2),
                    "equiv_diameter_mm": round(m.equiv_diameter_mm, 2),
                    "perimeter_mm": round(m.perimeter_mm, 2),
                    "circularity": round(m.circularity, 3),
                    "solidity": round(m.solidity, 3),
                    "aspect_ratio": round(m.aspect_ratio, 3),
                    "center_x": m.centroid[0],
                    "center_y": m.centroid[1],
                }
            )
    return out


def export_json_summary(
    calibration: CalibrationResult,
    stats: ParticleStatistics,
    filter_report: Optional[FilterReport],
    json_path: str,
) -> Path:
    """Export calibration metadata, filter counts, and D10/D50/D90 stats as JSON."""
    out = Path(json_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "calibration": asdict(calibration),
        "statistics": asdict(stats),
        "filtering": (
            {
                "total_input": filter_report.total_input,
                "rejected_count": filter_report.rejected_count,
                "reasons": filter_report.reasons,
            }
            if filter_report is not None
            else None
        ),
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def format_physical_table(
    metrics: List[PhysicalParticleMetrics],
    calibration: CalibrationResult,
    stats: ParticleStatistics,
) -> str:
    """Format calibrated physical particle measurements and D10/D50/D90 stats for console display."""
    if not metrics:
        return "No calibrated particles detected."

    header = (
        f"{'ID':>4} | {'Role':>6} | {'Class':>6} | {'Diam (mm)':>10} | "
        f"{'Area (mm^2)':>11} | {'Circ':>5} | {'Solid':>5} | {'Aspect':>6}"
    )
    sep = "-" * len(header)
    lines = [
        f"Calibration: {calibration.pixels_per_mm:.3f} px/mm "
        f"({calibration.mm_per_pixel:.4f} mm/px, method={calibration.method})",
        sep,
        header,
        sep,
    ]
    for m in metrics:
        role = "REF" if m.is_reference else "OBJ"
        lines.append(
            f"{'#' + str(m.particle_id):>4} | {role:>6} | {m.size_class:>6} | "
            f"{m.equiv_diameter_mm:10.2f} | {m.area_mm2:11.2f} | "
            f"{m.circularity:5.2f} | {m.solidity:5.2f} | {m.aspect_ratio:6.2f}"
        )

    lines.append(sep)
    lines.append(
        f"Stats: count={stats.count}, mean={stats.mean_diam_mm:.2f} +/- {stats.std_diam_mm:.2f} mm, "
        f"D10={stats.d10_mm:.2f} mm, D50={stats.d50_mm:.2f} mm, D90={stats.d90_mm:.2f} mm"
    )
    lines.append(
        f"Area: total={stats.total_area_mm2:.1f} mm^2, mean={stats.mean_area_mm2:.1f} mm^2, "
        f"mean_circularity={stats.mean_circularity:.2f}, buckets={stats.size_buckets}"
    )
    return "\n".join(lines)
