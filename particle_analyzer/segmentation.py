"""Step 2: turn the mask into a LABEL IMAGE where every particle has its own integer id (0 = background).

  contours  - every connected white blob is one particle (touching particles stay merged)
  watershed - splits touching blobs using the distance transform (session 6)
"""
import cv2
import numpy as np

from .config import Config
from .preprocess import make_mask


def _to_bgr(img: np.ndarray) -> np.ndarray:
    """cv2.watershed needs a 3-channel 8-bit image."""
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def contour_labels(mask: np.ndarray):
    n, labels = cv2.connectedComponents(mask, connectivity=8)
    return labels.astype(np.int32), n - 1


def watershed_labels(img: np.ndarray, mask: np.ndarray, split_ratio: float):
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)

    # seeds: pixels near the peak of THEIR OWN blob
    seeds = np.zeros(mask.shape, np.uint8)
    for i in range(1, n_cc):
        x, y, w, h, _ = stats[i]
        in_blob = cc[y:y + h, x:x + w] == i
        d = dist[y:y + h, x:x + w]
        peak = d[in_blob].max()
        seeds[y:y + h, x:x + w][in_blob & (d >= split_ratio * peak)] = 255

    _, markers = cv2.connectedComponents(seeds)       # 0 = not a seed, 1.. = seeds
    markers = markers.astype(np.int32) + 1            # 1 = background, 2.. = seeds
    markers[(mask > 0) & (seeds == 0)] = 0            # undecided
    markers = cv2.watershed(_to_bgr(img), markers)    # -1 = ridges where floods met

    labels = np.where(markers >= 2, markers - 1, 0).astype(np.float32)
    ridge = (markers == -1) & (mask > 0)              # give ridge pixels back, or every particle shrinks
    grown = cv2.dilate(labels, np.ones((3, 3), np.uint8))
    labels[ridge] = grown[ridge]
    return labels.astype(np.int32), n_cc - 1


def segment(img: np.ndarray, cfg: Config):
    """Returns (label_image, number_of_connected_blobs)."""
    mask = make_mask(img, cfg)
    if cfg.method == "contours":
        return contour_labels(mask)
    return watershed_labels(img, mask, cfg.split_ratio)