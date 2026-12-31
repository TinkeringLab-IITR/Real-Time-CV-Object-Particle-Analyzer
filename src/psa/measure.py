"""Measurement: find every particle in a mask and measure it.

Stage 5 (this file so far)::

    contours, labels = find_particles(mask, min_area_px=20)
    df = basic_measurements(contours, labels)     # one row per particle

Two views of the same particles
-------------------------------
* The **label image** (``labels``): an ``int32`` image the size of the mask.
  0 = background, 1 = particle 1, 2 = particle 2, ... Every *pixel* knows
  which particle it belongs to. Good for pixel counts, colouring, and later
  for watershed and the web app's overlays.
* The **contours** (``contours[i]`` is particle ``i + 1``): the outline of
  each particle as an ``(N, 1, 2)`` array of ``(x, y)`` points, OpenCV's
  format. Good for perimeter, polygon area, drawing, and (Stage 6) shape.

Both are returned together and always agree: ``contours[i]`` is the outline
of the pixels where ``labels == i + 1``.
"""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np
import pandas as pd

from .io import _check_array

__all__ = [
    "label_mask",
    "find_particles",
    "contour_area_shoelace",
    "basic_measurements",
    "BASIC_COLUMNS",
]

BASIC_COLUMNS = [
    "id",
    "area_px",
    "contour_area_px",
    "perimeter_px",
    "centroid_x",
    "centroid_y",
    "bbox_x",
    "bbox_y",
    "bbox_w",
    "bbox_h",
]


def _check_mask2d(mask: object, fn: str) -> np.ndarray:
    _check_array(mask)
    assert isinstance(mask, np.ndarray)
    if mask.ndim != 2:
        raise ValueError(
            f"{fn}: expected a 2D binary mask, got shape {mask.shape}. "
            "Threshold the image first: mask, _ = psa.segment.threshold(gray)."
        )
    return mask


def _check_connectivity(connectivity: object) -> int:
    if connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity!r}.")
    return int(connectivity)  # type: ignore[arg-type]


def label_mask(mask: np.ndarray, connectivity: int = 8) -> tuple[int, np.ndarray]:
    """Connected-component labelling: ``(n, labels)``.

    ``labels`` is ``int32``; 0 is background and the particles are numbered
    1..n in raster order (top-to-bottom, left-to-right by their first pixel).
    ``connectivity=8`` joins pixels that touch at a corner, ``4`` only those
    sharing an edge.
    """
    mask = _check_mask2d(mask, "label_mask")
    connectivity = _check_connectivity(connectivity)
    n, labels = cv2.connectedComponents((mask > 0).astype(np.uint8), connectivity=connectivity, ltype=cv2.CV_32S)
    return int(n - 1), labels


def find_particles(
    mask: np.ndarray,
    min_area_px: int = 1,
    max_area_px: int | None = None,
    connectivity: int = 8,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Find the particles in a binary mask: ``(contours, labels)``.

    Parameters
    ----------
    mask:
        2D mask, particles > 0 (``uint8`` 0/255 from Stages 3-4, or bool).
    min_area_px, max_area_px:
        Keep particles whose **pixel count** is in ``[min_area_px, max_area_px]``
        (``None`` = no upper limit). An upper limit is handy to drop a huge
        blob of background that slipped through thresholding.
    connectivity:
        8 (default) or 4; see ``docs/stage5_concepts.md``.

    Returns
    -------
    contours:
        list of ``(N, 1, 2)`` ``int32`` arrays, ``contours[i]`` = outer outline
        of particle ``i + 1``, in full-image ``(x, y)`` coordinates. Holes are
        ignored (``RETR_EXTERNAL``): a particle's size is its outer outline.
    labels:
        ``int32`` label image with only the kept particles, renumbered 1..n.
    """
    mask = _check_mask2d(mask, "find_particles")
    connectivity = _check_connectivity(connectivity)
    if isinstance(min_area_px, bool) or not isinstance(min_area_px, (int, np.integer)) or min_area_px < 0:
        raise ValueError(f"min_area_px must be an int >= 0, got {min_area_px!r}.")
    if max_area_px is not None and (not isinstance(max_area_px, (int, np.integer)) or max_area_px < min_area_px):
        raise ValueError(f"max_area_px must be None or an int >= min_area_px, got {max_area_px!r}.")

    fg = (mask > 0).astype(np.uint8)
    n, raw, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=connectivity, ltype=cv2.CV_32S)
    areas = stats[:, cv2.CC_STAT_AREA]
    keep = areas >= min_area_px
    if max_area_px is not None:
        keep &= areas <= max_area_px
    keep[0] = False

    # renumber the kept particles 1..k with a lookup table (fast, one pass)
    lut = np.zeros(n, np.int32)
    kept_ids = np.flatnonzero(keep)
    lut[kept_ids] = np.arange(1, kept_ids.size + 1, dtype=np.int32)
    labels = lut[raw]

    contours: list[np.ndarray] = []
    h, w = labels.shape
    for old in kept_ids:
        x, y, bw, bh = stats[old, :4]
        # work on a 1-px padded crop around the particle: much faster than
        # running findContours on the whole image once per particle
        x0, y0 = max(x - 1, 0), max(y - 1, 0)
        x1, y1 = min(x + bw + 1, w), min(y + bh + 1, h)
        crop = (raw[y0:y1, x0:x1] == old).astype(np.uint8)
        found, _ = cv2.findContours(crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=(int(x0), int(y0)))
        # one connected component has one outer border; max() is a safety net
        contours.append(max(found, key=len))
    return contours, labels


def contour_area_shoelace(contour: np.ndarray) -> float:
    """Polygon area of a contour with the shoelace formula (Green's theorem).

    ``A = 1/2 |sum_i (x_i * y_{i+1} - x_{i+1} * y_i)|``. Written out so you can
    compare it with ``cv2.contourArea`` (they agree exactly).
    """
    pts = np.asarray(contour, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 3:
        return 0.0
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y)))


def basic_measurements(contours: Sequence[np.ndarray], labels: np.ndarray | None = None) -> pd.DataFrame:
    """One row per particle: id, areas, perimeter, centroid and bounding box.

    Columns (all in pixels):

    * ``area_px``: number of pixels in the particle (needs ``labels``; without
      it, falls back to the contour area). The area every later stage uses.
    * ``contour_area_px``: area of the polygon through the boundary pixel
      *centres* (``cv2.contourArea``). Always smaller than ``area_px``, by
      about half the perimeter (Pick's theorem, see the concepts doc).
    * ``perimeter_px``: length of that polygon (``cv2.arcLength``).
    * ``centroid_x``, ``centroid_y``: mean pixel position (centre of mass);
      from the label image if given, else from the contour moments.
    * ``bbox_x``, ``bbox_y``, ``bbox_w``, ``bbox_h``: upright bounding box.

    ``id`` is 1-based and matches the label value.
    """
    n = len(contours)
    if labels is not None:
        _check_array(labels)
        if labels.ndim != 2:
            raise ValueError(f"labels must be 2D, got shape {labels.shape}.")
        lab = labels.ravel()
        counts = np.bincount(lab, minlength=n + 1).astype(np.float64)
        if counts.size > n + 1 and counts[n + 1:].any():
            raise ValueError("labels has more particles than contours; pass the pair returned by find_particles.")
        ys, xs = np.indices(labels.shape)
        with np.errstate(divide="ignore", invalid="ignore"):
            cx = np.bincount(lab, weights=xs.ravel(), minlength=n + 1) / counts
            cy = np.bincount(lab, weights=ys.ravel(), minlength=n + 1) / counts

    rows = []
    for i, c in enumerate(contours):
        pid = i + 1
        c_area = float(cv2.contourArea(c))
        perim = float(cv2.arcLength(c, closed=True))
        bx, by, bw, bh = cv2.boundingRect(c)
        if labels is not None:
            area = float(counts[pid])
            mx, my = float(cx[pid]), float(cy[pid])
        else:
            area = c_area
            m = cv2.moments(c)
            if m["m00"] > 0:
                mx, my = m["m10"] / m["m00"], m["m01"] / m["m00"]
            else:  # a line or a single point: average of the points
                pts = c.reshape(-1, 2)
                mx, my = float(pts[:, 0].mean()), float(pts[:, 1].mean())
        rows.append((pid, area, c_area, perim, mx, my, bx, by, bw, bh))

    df = pd.DataFrame(rows, columns=BASIC_COLUMNS)
    return df.astype({"id": "int64", "bbox_x": "int64", "bbox_y": "int64", "bbox_w": "int64", "bbox_h": "int64"})
