"""
measure.py
----------
Turns each particle mask into simple size measurements:
- area
- equivalent circular diameter (diameter of a circle with the same area)
- aspect ratio (major side / minor side of the tightest rotated box)
- touches_edge flag (True if the mask touches any border of the image)
- overlapping flag (True if the mask overlaps or is within 3 px of another mask)
- class label ("sharp" or "blurry")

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
OVERLAP_GAP_PX = 3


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


def _find_overlapping(masks, gap_px=OVERLAP_GAP_PX):
    """
    Return a list of True/False flags (one per mask).
    A mask is flagged True if it overlaps, or is within `gap_px` pixels of, another mask.
    """
    n = len(masks)
    flags = [False] * n
    if n < 2:
        return flags

    # Precompute bounding boxes expanded by gap_px so we only check nearby pairs.
    boxes = []
    for mask in masks:
        ys, xs = np.where(mask)
        if ys.size == 0:
            boxes.append(None)
        else:
            h, w = mask.shape[:2]
            boxes.append((
                max(0, int(ys.min()) - gap_px),
                min(h, int(ys.max()) + gap_px + 1),
                max(0, int(xs.min()) - gap_px),
                min(w, int(xs.max()) + gap_px + 1),
            ))

    # Circular kernel of radius gap_px checks exact pixel distance <= gap_px.
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * gap_px + 1, 2 * gap_px + 1)
    )

    for i in range(n):
        bi = boxes[i]
        if bi is None:
            continue
        yi0, yi1, xi0, xi1 = bi
        # Dilate only the cropped region around mask i for speed.
        crop_i = masks[i][yi0:yi1, xi0:xi1].astype(np.uint8)
        dilated_i = cv2.dilate(crop_i, kernel) > 0

        for j in range(i + 1, n):
            bj = boxes[j]
            if bj is None:
                continue
            yj0, yj1, xj0, xj1 = bj

            # Intersection of the two bounding boxes.
            y0 = max(yi0, yj0)
            y1 = min(yi1, yj1)
            x0 = max(xi0, xj0)
            x1 = min(xi1, xj1)
            if y0 >= y1 or x0 >= x1:
                continue

            sub_i = dilated_i[y0 - yi0 : y1 - yi0, x0 - xi0 : x1 - xi0]
            sub_j = masks[j][y0:y1, x0:x1]
            if np.any(sub_i & sub_j):
                flags[i] = True
                flags[j] = True

    return flags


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


def measure_masks(masks, microns_per_pixel=None, confidences=None, classes=None):
    """
    Measure every particle mask and return a pandas DataFrame.
    Edge-touching, overlapping, and blurry particles are kept in the table and flagged.
    """
    use_scale = microns_per_pixel is not None and microns_per_pixel > 0
    scale = float(microns_per_pixel) if use_scale else 1.0

    if confidences is None:
        confidences = [None] * len(masks)
    if classes is None:
        classes = ["sharp"] * len(masks)

    overlapping_flags = _find_overlapping(masks)

    rows = []
    for idx, (mask, conf, cls_name, is_overlap) in enumerate(
        zip(masks, confidences, classes, overlapping_flags), start=1
    ):
        area_px = float(np.count_nonzero(mask))
        diameter_px = 2.0 * math.sqrt(area_px / math.pi) if area_px > 0 else 0.0

        rows.append(
            {
                "particle_id": idx,
                "class": cls_name,
                "area": area_px * (scale ** 2),
                "equivalent_diameter": diameter_px * scale,
                "aspect_ratio": _aspect_ratio(mask),
                "touches_edge": _touches_image_edge(mask),
                "overlapping": is_overlap,
                "confidence": round(conf, 4) if conf is not None else None,
            }
        )

    columns = [
        "particle_id",
        "class",
        "area",
        "equivalent_diameter",
        "aspect_ratio",
        "touches_edge",
        "overlapping",
        "confidence",
    ]
    return pd.DataFrame(rows, columns=columns)


def get_valid_particles(df):
    """Return only sharp particles that do NOT touch the image edge or overlap."""
    if df.empty:
        return df.copy()
    keep = ~df["touches_edge"]
    if "overlapping" in df.columns:
        keep = keep & ~df["overlapping"]
    if "class" in df.columns:
        keep = keep & (df["class"] != "blurry")
    return df[keep].copy()


def summarize_sizes(df):
    """
    Compute summary statistics from valid (sharp, non-edge, non-overlapping) particles.
    Returns counts and size metrics (mean, std, min, max, D10, D50, D90).
    """
    valid = get_valid_particles(df)
    excluded_edge = int(df["touches_edge"].sum()) if "touches_edge" in df.columns and not df.empty else 0
    excluded_overlapping = int(df["overlapping"].sum()) if "overlapping" in df.columns and not df.empty else 0
    excluded_blurry = int((df["class"] == "blurry").sum()) if "class" in df.columns and not df.empty else 0

    if valid.empty:
        return {
            "total": len(df),
            "valid": 0,
            "excluded_edge": excluded_edge,
            "excluded_overlapping": excluded_overlapping,
            "excluded_blurry": excluded_blurry,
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
        "excluded_edge": excluded_edge,
        "excluded_overlapping": excluded_overlapping,
        "excluded_blurry": excluded_blurry,
        "mean": float(np.mean(diameters)),
        "std": float(np.std(diameters)),
        "min": float(np.min(diameters)),
        "max": float(np.max(diameters)),
        "d10": float(d10),
        "d50": float(d50),
        "d90": float(d90),
    }
