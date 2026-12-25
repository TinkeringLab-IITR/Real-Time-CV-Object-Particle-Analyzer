import cv2
import numpy as np


def fix_polarity(mask):
    """Flip the mask if most of the border is white (i.e. particles are bright)."""
    sides = [np.mean(mask[0, :] == 255), np.mean(mask[-1, :] == 255),
             np.mean(mask[:, 0] == 255), np.mean(mask[:, -1] == 255)]
    if np.median(sides) > 0.5:
        mask = 255 - mask
    return mask


def segment_classical(img_bgr, blur=5, min_area=30, peak_ratio=0.35,
                      ignore_boxes=(), grow=1):
    """Otsu + watershed. Returns a label image: 1 = background, -1 = boundary, 2.. = particles."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    smooth = cv2.GaussianBlur(gray, (blur, blur), 0) if blur else gray
    _, mask = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    mask = fix_polarity(mask)

    for (x0, y0, x1, y1) in ignore_boxes:
        mask[y0:y1, x0:x1] = 0

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    clean = mask.copy()
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            clean[labels == i] = 0

    dist = cv2.distanceTransform(clean, cv2.DIST_L2, 5)
    if dist.max() == 0:                                   # nothing found
        return np.ones(gray.shape, dtype=np.int32)
    peaks = (dist > peak_ratio * dist.max()).astype("uint8") * 255
    _, markers = cv2.connectedComponents(peaks)
    markers = markers + 1
    markers[(clean == 255) & (peaks == 0)] = 0
    result = cv2.watershed(img_bgr, markers)

    if grow > 0:                                          # the 1-px fix found in evaluation
        kernel = np.ones((3, 3), np.uint8)
        grown = np.ones_like(result)
        for lab in np.unique(result):
            if lab > 1:
                m = cv2.dilate((result == lab).astype("uint8"), kernel, iterations=grow)
                grown[(m > 0) & (grown == 1)] = lab
        result = grown
    return result