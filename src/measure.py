"""Measurements: contours -> per-particle table + size-distribution stats."""
import math

import cv2
import numpy as np
import pandas as pd


def measure_contours(contours, um_per_px=1.0, pixel_scale=1.0):
    """Return a DataFrame with one row per particle.

    um_per_px: calibration (microns per pixel). Leave at 1.0 to stay in pixels.
    """
    rows = []
    for i, c in enumerate(contours, start=1):
        area_px = cv2.contourArea(c) * pixel_scale ** 2
        if area_px <= 0:
            continue
        perimeter = cv2.arcLength(c, True) * pixel_scale
        eq_diam_px = math.sqrt(4 * area_px / math.pi)

        (_, _), (w, h), _ = cv2.minAreaRect(c)
        long_side, short_side = max(w, h), min(w, h)
        aspect = long_side / short_side if short_side > 0 else float("nan")

        circularity = 4 * math.pi * area_px / (perimeter ** 2) if perimeter > 0 else float("nan")

        m = cv2.moments(c)
        cx = m["m10"] / m["m00"] if m["m00"] else 0
        cy = m["m01"] / m["m00"] if m["m00"] else 0

        rows.append({
            "id": i,
            "centroid_x": round(cx * pixel_scale, 1),
            "centroid_y": round(cy * pixel_scale, 1),
            "area_px": round(area_px, 1),
            "equiv_diameter_px": round(eq_diam_px, 2),
            "area_um2": area_px * um_per_px ** 2,
            "equiv_diameter_um": eq_diam_px * um_per_px,
            "aspect_ratio": round(aspect, 3),
            "circularity": round(circularity, 3),
        })
    return pd.DataFrame(rows, columns=["id", "centroid_x", "centroid_y", "area_px",
                                       "equiv_diameter_px", "area_um2", "equiv_diameter_um",
                                       "aspect_ratio", "circularity"])


def size_stats(df, column="equiv_diameter_um"):
    """Summary of the size distribution (number-based percentiles)."""
    if df.empty:
        return {}
    d = df[column].to_numpy()
    return {
        "count": int(len(d)),
        "mean": float(np.mean(d)),
        "std": float(np.std(d)),
        "min": float(np.min(d)),
        "max": float(np.max(d)),
        "D10": float(np.percentile(d, 10)),
        "D50": float(np.percentile(d, 50)),
        "D90": float(np.percentile(d, 90)),
    }
