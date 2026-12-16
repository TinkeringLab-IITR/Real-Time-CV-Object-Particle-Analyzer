import math
from time import perf_counter

import cv2
import numpy as np


def scale(a, b, reference_mm):
    pixels = math.dist(a, b)
    if pixels < 10 or not math.isfinite(reference_mm) or reference_mm <= 0:
        raise ValueError("Use a positive reference length and marks at least 10 pixels apart.")
    return reference_mm / pixels


def detect(image, light_objects=False):
    """Return candidate boxes, pixel dimensions or rejection reasons, and elapsed ms."""
    start = perf_counter()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    mode = cv2.THRESH_BINARY if light_objects else cv2.THRESH_BINARY_INV
    _, mask = cv2.threshold(blurred, 0, 255, mode | cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height, width = gray.shape
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < max(100, gray.size * 0.0005):
            continue
        x, y, w, h = cv2.boundingRect(contour)
        rect = cv2.minAreaRect(contour)
        short, long = sorted(rect[1])
        reason = ""
        if x <= 1 or y <= 1 or x+w >= width-1 or y+h >= height-1:
            reason = "clipped"
        elif short < 10:
            reason = "too thin"
        elif area / (short * long) < 0.88:
            reason = "irregular"
        elif area > gray.size * 0.7:
            reason = "check background"
        candidates.append((np.rint(cv2.boxPoints(rect)).astype(np.int32),
                           (long, short) if not reason else None, reason))
    return candidates, (perf_counter() - start) * 1000


def errors(estimate, actual):
    if any(not math.isfinite(x) or x <= 0 for x in (*estimate, *actual)):
        raise ValueError("Dimensions must be positive finite numbers.")
    return [abs(a-b) for a, b in zip(sorted(estimate), sorted(actual))]
