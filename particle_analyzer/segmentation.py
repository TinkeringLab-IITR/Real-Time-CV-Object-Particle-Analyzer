"""Turn a mask into separate particles.

The result is a label image: 0 is background, 1 is the first particle, 2 is the second one, and so
on. The synthetic images describe their true answer in the same way, so the two can be compared.
"""

import math

import cv2
import numpy as np
from skimage.morphology import local_maxima, reconstruction
from skimage.segmentation import watershed

# How narrow the neck between two particles must be, compared with the smaller particle's own
# width, before they count as two. Lower splits less. scripts/compare_splitting.py tests it.
NECK_RATIO = 0.85


def label_blobs(mask: np.ndarray) -> np.ndarray:
    """Give each connected white area its own number. Particles that touch count as one."""
    _count, labels = cv2.connectedComponents(mask)
    return labels


def split_touching(mask: np.ndarray, neck_ratio: float = NECK_RATIO) -> np.ndarray:
    """Like label_blobs, but particles that touch or overlap a little get separate numbers.

    Think of the mask as a landscape in which every particle is a lake, deepest in the middle. Two
    touching particles are two lakes joined by a shallow neck. Find the deepest point of each lake,
    let water rise from all of them at once, and put the border where the waters meet.
    """
    if not 0 < neck_ratio < 1:
        raise ValueError("neck_ratio must be between 0 and 1")
    # For every white pixel, the distance to the nearest black one. In the middle of a particle
    # that is half of its width, and at a neck it is half of the width of the neck.
    depth = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    starts = label_blobs(_lake_centres(depth, neck_ratio))
    return watershed(-depth, starts, mask=mask > 0, connectivity=2)


def _lake_centres(depth: np.ndarray, neck_ratio: float) -> np.ndarray:
    """Mark the deepest place of each particle with 255.

    Simply taking every local maximum would give several per particle, because a slightly bumpy
    outline makes small extra ones. A maximum only counts if the way from it to any deeper place
    leads through a neck that is narrower than `neck_ratio` times its own depth.
    """
    # With logarithms, "85% of the depth" becomes "this much lower", the same step for large and
    # for small particles. Background gets half a pixel, because the logarithm of 0 doesn't exist.
    log_depth = np.log(np.maximum(depth, 0.5))
    # Lower everything by that step, then let it grow back, but never across a neck. Maxima that
    # stand out by less than the step drown in the growth of their deeper neighbour.
    lowered = log_depth + math.log(neck_ratio)
    regrown = reconstruction(lowered, log_depth, method="dilation")
    return np.where(local_maxima(regrown), 255, 0).astype(np.uint8)
