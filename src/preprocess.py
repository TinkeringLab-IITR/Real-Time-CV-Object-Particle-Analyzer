"""Basic OpenCV preprocessing pipeline: grayscale, blur, threshold, and cleanup."""

from dataclasses import dataclass
from typing import Tuple
import cv2
import numpy as np


@dataclass
class PreprocessConfig:
    """Runtime parameters for converting a color frame into a binary mask."""

    blur_kernel: int = 5
    use_adaptive: bool = False
    adaptive_block_size: int = 31
    adaptive_c: int = 8
    invert_binary: bool = True
    morph_kernel: int = 3


def _make_odd_at_least(value: int, minimum: int) -> int:
    value = max(value, minimum)
    return value + 1 if value % 2 == 0 else value


def preprocess_frame(
    bgr_frame: np.ndarray,
    config: PreprocessConfig = PreprocessConfig(),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert a BGR image into:
      - gray: single-channel grayscale image
      - blurred: Gaussian-smoothed grayscale image
      - mask: binary image where white (255) = object/particle, black (0) = background
    """
    if bgr_frame is None or bgr_frame.size == 0:
        raise ValueError("Input frame is empty")

    # 1. Grayscale: collapse 3 color channels (B, G, R) into brightness (0..255).
    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)

    # 2. Gaussian blur: smooth out tiny sensor speckles before thresholding.
    k_blur = _make_odd_at_least(config.blur_kernel, 1)
    blurred = cv2.GaussianBlur(gray, (k_blur, k_blur), 0) if k_blur > 1 else gray

    # 3. Thresholding: turn pixels into pure white (255) or black (0).
    thresh_mode = cv2.THRESH_BINARY_INV if config.invert_binary else cv2.THRESH_BINARY
    if config.use_adaptive:
        block = _make_odd_at_least(config.adaptive_block_size, 3)
        mask = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            thresh_mode,
            block,
            config.adaptive_c,
        )
    else:
        _, mask = cv2.threshold(blurred, 0, 255, thresh_mode | cv2.THRESH_OTSU)

    # 4. Morphological cleanup: remove stray white dots and fill tiny pinholes.
    if config.morph_kernel > 0:
        k_morph = _make_odd_at_least(config.morph_kernel, 3)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_morph, k_morph))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    return gray, blurred, mask
