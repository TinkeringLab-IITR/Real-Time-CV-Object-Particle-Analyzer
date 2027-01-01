"""Build a foreground mask. Auto mode estimates the background for each image."""
import cv2
import numpy as np

MODES = ("auto", "otsu", "flatten", "background")


def _edges(a):
    return np.concatenate((a[0], a[-1], a[:, 0], a[:, -1]))


def _flatten(gray, dark):
    """Estimate gradual lighting changes at low resolution, then subtract them."""
    h, w = gray.shape
    scale = min(1, 192 / max(h, w))
    thumb = cv2.resize(gray, (max(1, round(w * scale)), max(1, round(h * scale))),
                       interpolation=cv2.INTER_AREA)
    k = max(9, min(thumb.shape) // 5) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(thumb, cv2.MORPH_CLOSE if dark else cv2.MORPH_OPEN, kernel)
    bg = cv2.resize(cv2.GaussianBlur(bg, (0, 0), k / 9), (w, h))
    return cv2.subtract(bg, gray) if dark else cv2.subtract(gray, bg)


def _automatic_mode(img, gray):
    # Sample opposing sides to distinguish a gradient from a single dark border.
    sides = [np.median(side) for side in (gray[0], gray[-1], gray[:, 0], gray[:, -1])]
    if np.ptp(sides) > 30 and np.std(_edges(gray)) < np.ptp(sides) * 0.4:
        return "flatten"
    # Sensor noise can have a large channel spread on a single grayscale pixel.
    sample = cv2.GaussianBlur(img, (5, 5), 0)[::max(1, len(img) // 200), ::max(1, img.shape[1] // 200)]
    if np.mean(np.ptp(sample, axis=2) > 28) > 0.005:
        return "background"
    return "otsu"


def prepare_mask(img, invert=None, blur_ksize=3, open_iter=0, close_iter=0,
                 mode="auto", bg_tol=28):
    """Return mask and selected mode. None polarity assumes the border is background."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    k = max(1, int(blur_ksize)) | 1
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    auto = mode == "auto"
    if auto:
        mode = _automatic_mode(img, gray)
    if mode == "background":
        bg = np.median(_edges(img), axis=0).astype(np.uint8)
        diff = cv2.absdiff(img, tuple(map(int, bg))).max(axis=2)
        mask = cv2.threshold(cv2.GaussianBlur(diff, (k, k), 0), bg_tol, 255,
                             cv2.THRESH_BINARY)[1]
        # Bridge small gaps in textured objects without merging nearby items.
        close_iter = max(close_iter, 1)
    else:
        smooth = cv2.GaussianBlur(gray, (k, k), 0)
        cutoff, bright = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        if invert is None:
            invert = np.median(_edges(smooth)) > cutoff
        if mode == "flatten":
            contrast = _flatten(smooth, invert)
            mask = cv2.threshold(contrast, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
        else:
            mask = cv2.bitwise_not(bright) if invert else bright
            # Otsu will split a single noisy background into two arbitrary classes.
            # Use the border's robust noise estimate when the two classes overlap.
            if auto and np.any(mask) and not np.all(mask):
                border = _edges(smooth).astype(float)
                bg = np.median(border)
                sigma = 1.4826 * np.median(np.abs(border - bg))
                if sigma > 0:
                    difference = abs(cv2.mean(smooth, mask)[0] -
                                     cv2.mean(smooth, cv2.bitwise_not(mask))[0])
                    if difference < 3 * sigma:
                        threshold = bg - 4 * sigma if invert else bg + 4 * sigma
                        mask = cv2.threshold(smooth, threshold, 255, cv2.THRESH_BINARY_INV
                                             if invert else cv2.THRESH_BINARY)[1]
        if np.ptp(smooth) == 0 or (auto and np.ptp(smooth) < 6):
            mask.fill(0)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    if open_iter:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=open_iter)
    if close_iter:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=close_iter)
    if auto:
        # Remove solid caption bars at the edge of some photos.
        h, w = mask.shape
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, cw, ch = cv2.boundingRect(c)
            if ((cw == w and ch < h / 5 and (y == 0 or y + ch == h)) or
                    (ch == h and cw < w / 5 and (x == 0 or x + cw == w))):
                cv2.drawContours(mask, [c], 0, 0, -1)
    return mask, mode


def preprocess(*args, **kwargs):
    """Return only the binary mask for callers that do not need the selected mode."""
    return prepare_mask(*args, **kwargs)[0]
