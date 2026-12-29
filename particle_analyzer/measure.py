"""Step 3: geometry of every labelled particle, plus pixel -> real-unit calibration."""
import math

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage

from .config import Config


def size_column(cfg: Config) -> str:
    """Name of the equivalent-diameter column in the calibrated unit."""
    return "equiv_diameter_px" if cfg.unit == "px" else f"equiv_diameter_{cfg.unit}"


def um_per_pixel(known_length: float, pixel_length: float) -> float:
    """Calibration from a scale bar: `known_length` (your unit) spans `pixel_length` pixels."""
    if pixel_length <= 0 or known_length <= 0:
        raise ValueError("lengths must be positive")
    return known_length / pixel_length


def measure_labels(labels: np.ndarray, cfg: Config):
    """Returns (table with one row per particle, list of contours aligned with the rows)."""
    H, W = labels.shape
    s = cfg.um_per_px
    rows, contours = [], []

    # find_objects gives each label's bounding box, so we crop instead of scanning the whole image
    for lab, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        y0, x0 = sl[0].start, sl[1].start
        roi = (labels[sl] == lab).astype(np.uint8)
        area = int(roi.sum())
        if area < cfg.min_area_px or area > cfg.max_area_frac * H * W:
            continue
        touches = (sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == H or sl[1].stop == W)
        if cfg.exclude_border and touches:
            continue

        padded = cv2.copyMakeBorder(roi, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        cnts, _ = cv2.findContours(padded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        perimeter = cv2.arcLength(c, True)

        if len(c) >= 5:
            _, (d1, d2), _ = cv2.fitEllipse(c)
        else:
            _, (d1, d2), _ = cv2.minAreaRect(c)
        major, minor = max(d1, d2), max(min(d1, d2), 1e-6)

        m = cv2.moments(roi, binaryImage=True)
        cx, cy = x0 + m["m10"] / m["m00"], y0 + m["m01"] / m["m00"]
        eq_d = math.sqrt(4 * area / math.pi)

        row = {
            "particle_id": len(rows) + 1,
            "centroid_x_px": round(cx, 1),
            "centroid_y_px": round(cy, 1),
            "area_px": area,
            "equiv_diameter_px": round(eq_d, 3),
            "perimeter_px": round(perimeter, 2),
            "major_axis_px": round(major, 2),
            "minor_axis_px": round(minor, 2),
            "aspect_ratio": round(major / minor, 3),
            "circularity": round(min(1.0, 4 * math.pi * area / perimeter ** 2), 3) if perimeter > 0 else 0.0,
            "touches_border": bool(touches),
        }
        if cfg.unit != "px":
            u = cfg.unit
            row[f"area_{u}2"] = round(area * s ** 2, 4)               # areas scale with the SQUARE
            row[f"equiv_diameter_{u}"] = round(eq_d * s, 4)           # lengths scale linearly
            row[f"perimeter_{u}"] = round(perimeter * s, 3)
            row[f"major_axis_{u}"] = round(major * s, 3)
            row[f"minor_axis_{u}"] = round(minor * s, 3)
        rows.append(row)
        contours.append(c + np.array([[[x0 - 1, y0 - 1]]], dtype=c.dtype))   # back to full-image coordinates

    return pd.DataFrame(rows), contours