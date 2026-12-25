import cv2
import numpy as np
import re

UNIT_MAP = {"nm": "nm", "um": "um", "µm": "um", "μm": "um"}
_LABEL = re.compile(r"(\d+(?:[.,]\d+)?)\s*(nm|um|µm|μm)", re.IGNORECASE)


def parse_scale_text(text):
    """'25 nm' -> (25.0, 'nm'); '0.5 µm' -> (0.5, 'um'); otherwise None."""
    m = _LABEL.search(text.replace(" ", " "))
    if not m:
        return None
    value = float(m.group(1).replace(",", "."))
    return value, UNIT_MAP[m.group(2).lower()]


def read_scale_label(img_bgr, reader, bar_box=None):
    """
    OCR the scale label. Looks near the bar first (if given), then the whole image.
    reader: an easyocr.Reader. Returns (value, unit) or None.
    """
    H, W = img_bgr.shape[:2]
    regions = []
    if bar_box is not None:
        x, y, w, h = bar_box
        pad = max(40, 4 * h)
        regions.append(img_bgr[max(0, y - pad):min(H, y + h + pad),
                               max(0, x - w // 2):min(W, x + w + w // 2)])
    regions.append(img_bgr)
    for region in regions:
        texts = reader.readtext(region, detail=0)
        for t in [" ".join(texts)] + texts:          # joined first: "25" and "nm" may come apart
            found = parse_scale_text(t)
            if found:
                return found
    return None


def detect_scale_bar(img_bgr):
    """
    Find a solid horizontal bar (dark or bright). Returns (length_px, (x, y, w, h)) or None.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    run = max(15, int(0.04 * W))                                  # minimum horizontal run
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (run, 1))
    best = None
    for flag in (cv2.THRESH_BINARY_INV, cv2.THRESH_BINARY):      # dark bar, then bright bar
        _, m = cv2.threshold(gray, 0, 255, flag + cv2.THRESH_OTSU)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)          # keep only long horizontal runs
        n, _, stats, _ = cv2.connectedComponentsWithStats(m)
        for x, y, w, h, area in stats[1:]:
            long_and_thin = w >= 5 * h and 2 <= h <= 40
            big_enough = 0.05 * W <= w <= 0.7 * W
            solid = area >= 0.75 * w * h
            inside = x > 0 and x + w < W and y > 0 and y + h < H
            if long_and_thin and big_enough and solid and inside:
                score = w + y / H * 50                            # prefer long bars near the bottom
                if best is None or score > best[0]:
                    best = (score, int(w), (int(x), int(y), int(w), int(h)))
    return None if best is None else (best[1], best[2])


def scale_from_known_length(known_length, length_px):
    """Physical units per pixel, e.g. 200 nm over 73 px -> 2.74 nm/px."""
    if length_px <= 0 or known_length <= 0:
        raise ValueError("known_length and length_px must be positive")
    return known_length / length_px


def apply_calibration(df, units_per_px, unit="um"):
    """Add physical columns to a measure_particles table. Lengths x scale, areas x scale^2."""
    out = df.copy()
    for col in ["ecd_px", "major_axis_px", "minor_axis_px", "perimeter_px"]:
        out[col.replace("_px", f"_{unit}")] = out[col] * units_per_px
    out[f"area_{unit}2"] = out["area_px"] * units_per_px ** 2
    return out