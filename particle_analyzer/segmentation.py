"""Turn a mask into separate particles.

The result is a label image: 0 is background, 1 is the first particle, 2 is the second one, and so
on. The synthetic images describe their true answer in the same way, so the two can be compared.
"""

import cv2
import numpy as np


def label_blobs(mask: np.ndarray) -> np.ndarray:
    """Give each connected white area its own number. Particles that touch count as one."""
    _count, labels = cv2.connectedComponents(mask)
    return labels
