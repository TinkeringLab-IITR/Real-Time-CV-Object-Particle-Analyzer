"""Classical preprocessing and watershed segmentation for particle images."""

import cv2
import numpy as np


def segment_particles(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return a watershed label map and a BGR visualization for an RGB image."""
    if image is None or image.size == 0:
        raise ValueError("Image is empty")

    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Choose the polarity with fewer foreground pixels, which usually treats
    # dark microscope particles on a bright background as foreground.
    binary = otsu if np.count_nonzero(otsu) < otsu.size / 2 else cv2.bitwise_not(otsu)
    kernel = np.ones((3, 3), np.uint8)
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
    sure_bg = cv2.dilate(cleaned, kernel, iterations=3)
    distance = cv2.distanceTransform(cleaned, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(distance, 0.35 * distance.max(), 255, 0)
    sure_fg = sure_fg.astype(np.uint8)
    unknown = cv2.subtract(sure_bg, sure_fg)
    count, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(bgr.copy(), markers)

    overlay = bgr.copy()
    overlay[markers == -1] = (0, 0, 255)
    return markers, cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
