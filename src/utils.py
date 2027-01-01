"""Small helper functions shared by the rest of the project."""
import math
import os
import sys

import cv2


def load_image(path):
    """Read an image, or exit with a clear message if it cannot be read."""
    img = cv2.imread(path)
    if img is None:
        print(f"Could not read image: {path}")
        print("Check that the file exists and the name/extension is correct.")
        sys.exit(1)
    return img


def ensure_dir(path):
    """Create a folder if it does not exist yet and return its path."""
    os.makedirs(path, exist_ok=True)
    return path


def resize_to_width(img, max_width=1000):
    """Shrink a big image so its width is at most max_width.

    Returns (resized_image, scale_factor). scale_factor is 1.0 if no resize
    happened. If you shrink an image, remember that one new pixel covers
    1/scale_factor original pixels, so multiply your microns-per-pixel
    calibration by (1 / scale_factor).
    """
    h, w = img.shape[:2]
    if max_width is None or w <= max_width:
        return img, 1.0
    factor = max_width / w
    resized = cv2.resize(img, (max_width, max(1, round(h * factor))), interpolation=cv2.INTER_AREA)
    return resized, factor


def calibrate(known_length_um, length_in_pixels):
    """Microns-per-pixel from a reference object of known size.

    Example: a scale bar that is 100 um long measures 250 px in the image:
        um_per_px = calibrate(100, 250)   # -> 0.4
    """
    if not math.isfinite(known_length_um) or known_length_um <= 0:
        raise ValueError("known_length_um must be finite and positive")
    if not math.isfinite(length_in_pixels) or length_in_pixels <= 0:
        raise ValueError("length_in_pixels must be finite and positive")
    return known_length_um / length_in_pixels


def timestamped_name(prefix, ext):
    """Return e.g. 'report_20261220_172400.csv' for unique output file names."""
    from datetime import datetime
    return f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}.{ext}"
