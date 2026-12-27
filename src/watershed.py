"""Week 2: Distance Transform + Watershed segmentation for separating touching particles."""

from dataclasses import dataclass
from typing import List
import cv2
import numpy as np

from contours import ParticleMetrics, measure_contours


@dataclass
class WatershedConfig:
    """Parameters for Distance Transform + Marker-Controlled Watershed."""

    dist_thresh_ratio: float = 0.65
    bg_dilate_iterations: int = 2
    morph_kernel: int = 3
    min_area_px: float = 40.0


@dataclass
class WatershedResult:
    """Intermediate and final outputs from the Watershed segmentation pipeline."""

    filled_mask: np.ndarray
    dist_transform: np.ndarray
    sure_fg: np.ndarray
    markers: np.ndarray
    contours: List[np.ndarray]
    metrics: List[ParticleMetrics]


def fill_mask_holes(binary_mask: np.ndarray) -> np.ndarray:
    """Fill internal holes (such as bright specular reflections or coin engravings)."""
    filled = np.zeros_like(binary_mask)
    ext_contours, _ = cv2.findContours(
        binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if ext_contours:
        cv2.drawContours(filled, ext_contours, -1, 255, cv2.FILLED)
    return filled


def segment_watershed(
    bgr_frame: np.ndarray,
    binary_mask: np.ndarray,
    config: WatershedConfig = WatershedConfig(),
) -> WatershedResult:
    """
    Separate touching or overlapping particles using:
      1. Hole filling on the binary mask
      2. Euclidean Distance Transform (cv2.distanceTransform)
      3. Per-component relative distance thresholding for sure-foreground markers
         (preserves small isolated particles even when large ones exist in the same frame)
      4. Marker-controlled cv2.watershed on the BGR image
    """
    filled_mask = fill_mask_holes(binary_mask)

    dist = cv2.distanceTransform(filled_mask, cv2.DIST_L2, 5)
    # Smooth distance map slightly to avoid spurious double peaks inside irregular blobs
    dist_smooth = cv2.GaussianBlur(dist, (5, 5), 0)

    # Compute sure-foreground peaks relative to each connected blob's local maximum
    sure_fg = np.zeros_like(filled_mask)
    num_blobs, blob_labels = cv2.connectedComponents(filled_mask)
    ratio = float(np.clip(config.dist_thresh_ratio, 0.15, 0.90))

    for blob_id in range(1, num_blobs):
        blob_mask = blob_labels == blob_id
        blob_area = int(np.count_nonzero(blob_mask))
        if blob_area < config.min_area_px:
            continue
        blob_dist = dist_smooth * blob_mask
        peak = float(blob_dist.max())
        if peak <= 0.0:
            continue
        sure_fg[blob_dist >= ratio * peak] = 255

    # Only foreground pixels outside sure_fg are unknown (0); background is strictly 1
    unknown = cv2.subtract(filled_mask, sure_fg)

    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0

    # High-wall binary elevation: background = 0, foreground = 255.
    # Because |255 - 0| = 255 at the mask boundary, background never leaks inward;
    # inside the foreground |255 - 255| = 0, so markers expand symmetrically outward
    # and meet cleanly along the perpendicular neck between touching particles.
    topo_bgr = cv2.cvtColor(filled_mask, cv2.COLOR_GRAY2BGR)
    markers = cv2.watershed(topo_bgr, markers.astype(np.int32))
    markers[filled_mask == 0] = 1

    contours: List[np.ndarray] = []
    for label_id in np.unique(markers):
        # -1 = watershed boundary ridge, 1 = background
        if label_id <= 1:
            continue
        region = np.zeros_like(filled_mask)
        region[markers == label_id] = 255
        found, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not found:
            continue
        largest = max(found, key=cv2.contourArea)
        if cv2.contourArea(largest) >= config.min_area_px:
            contours.append(largest)

    contours.sort(key=cv2.contourArea, reverse=True)
    metrics = measure_contours(contours)

    return WatershedResult(
        filled_mask=filled_mask,
        dist_transform=dist,
        sure_fg=sure_fg,
        markers=markers,
        contours=contours,
        metrics=metrics,
    )
