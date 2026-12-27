"""
measure.py
----------
Turns each particle mask into simple size measurements:
- area
- equivalent circular diameter (diameter of a circle with the same area)
- aspect ratio (major side / minor side of the tightest rotated box)
- touches_edge flag (True if the mask touches any border of the image)

If no microns-per-pixel scale is given, units stay in pixels ("px" and "px²").
"""

import math
import cv2
import numpy as np
import pandas as pd


def get_unit_labels(microns_per_pixel):
    """Return (length_unit, area_unit) based on whether a valid scale was entered."""
    if microns_per_pixel is not None and microns_per_pixel > 0:
        return "µm", "µm²"
    return "px", "px²"


EDGE_MARGIN_PX = 5


def _touches_image_edge(mask, margin=EDGE_MARGIN_PX):
    """
    Return True if the particle outline comes within `margin` pixels (inclusive)
    of any image border: top, bottom, left, or right.
    """
    ys, xs = np.where(mask)
    if ys.size == 0:
        return False

    height, width = mask.shape[:2]
    dist_top = int(ys.min())
    dist_bottom = int((height - 1) - ys.max())
    dist_left = int(xs.min())
    dist_right = int((width - 1) - xs.max())

    return min(dist_top, dist_bottom, dist_left, dist_right) <= margin


def _aspect_ratio(mask):
    """Compute aspect ratio (major / minor >= 1.0) using a rotated bounding box."""
    mask_u8 = mask.astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    (_, _), (w, h), _ = cv2.minAreaRect(largest)
    short_side = min(w, h)
    long_side = max(w, h)
    if short_side <= 0:
        return None
    return float(long_side / short_side)


def measure_masks(masks, microns_per_pixel=None, confidences=None):
    """
    Measure every particle mask and return a pandas DataFrame.
    Edge-touching particles are kept in the table and flagged with touches_edge=True.
    """
    use_scale = microns_per_pixel is not None and microns_per_pixel > 0
    scale = float(microns_per_pixel) if use_scale else 1.0

    if confidences is None:
        confidences = [None] * len(masks)

    rows = []
    for idx, (mask, conf) in enumerate(zip(masks, confidences), start=1):
        area_px = float(np.count_nonzero(mask))
        diameter_px = 2.0 * math.sqrt(area_px / math.pi) if area_px > 0 else 0.0

        rows.append(
            {
                "particle_id": idx,
                "area": area_px * (scale ** 2),
                "equivalent_diameter": diameter_px * scale,
                "aspect_ratio": _aspect_ratio(mask),
                "touches_edge": _touches_image_edge(mask),
                "confidence": round(conf, 4) if conf is not None else None,
            }
        )

    columns = [
        "particle_id",
        "area",
        "equivalent_diameter",
        "aspect_ratio",
        "touches_edge",
        "confidence",
    ]
    return pd.DataFrame(rows, columns=columns)


def get_valid_particles(df):
    """Return only particles that do NOT touch the image edge."""
    if df.empty:
        return df.copy()
    return df[~df["touches_edge"]].copy()


def summarize_sizes(df):
    """
    Compute summary statistics from valid (non-edge) particles.
    Returns a dictionary with count, mean, median (D50), std, min, max, D10, D90.
    """
    valid = get_valid_particles(df)
    excluded_count = len(df) - len(valid)

    if valid.empty:
        return {
            "total": len(df),
            "valid": 0,
            "excluded_edge": excluded_count,
            "mean": None,
            "std": None,
            "min": None,
            "max": None,
            "d10": None,
            "d50": None,
            "d90": None,
        }

    diameters = valid["equivalent_diameter"].to_numpy(dtype=float)
    d10, d50, d90 = np.percentile(diameters, [10, 50, 90])

    return {
        "total": len(df),
        "valid": len(valid),
        "excluded_edge": excluded_count,
        "mean": float(np.mean(diameters)),
        "std": float(np.std(diameters)),
        "min": float(np.min(diameters)),
        "max": float(np.max(diameters)),
        "d10": float(d10),
        "d50": float(d50),
        "d90": float(d90),
    }
