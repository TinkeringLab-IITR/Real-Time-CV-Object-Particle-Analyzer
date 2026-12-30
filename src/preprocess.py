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
    # Week 4 lighting robustness options (off by default for backwards compatibility)
    normalize_illumination: bool = False
    illumination_sigma: float = 45.0
    use_clahe: bool = False
    clahe_clip_limit: float = 2.5


def _make_odd_at_least(value: int, minimum: int) -> int:
    value = max(value, minimum)
    return value + 1 if value % 2 == 0 else value


def normalize_background_illumination(
    gray: np.ndarray,
    sigma: float = 45.0,
    dark_objects: bool = True,
) -> np.ndarray:
    """
    Flatten uneven lighting, heavy directional shadows, and radial spotlight vignettes
    by fitting a smooth 2D quadratic illumination surface B(x, y) via iteratively
    reweighted least squares (rejecting foreground objects) and dividing it out.
    """
    h, w = gray.shape[:2]
    sw, sh = min(160, w), min(120, h)
    small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)

    xs = np.linspace(-1.0, 1.0, sw, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, sh, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    design = np.column_stack(
        [
            np.ones(sw * sh, dtype=np.float32),
            xx.ravel(),
            yy.ravel(),
            (xx * xx).ravel(),
            (xx * yy).ravel(),
            (yy * yy).ravel(),
        ]
    )
    vals = small.ravel()

    # Iteratively fit B(x, y) to background pixels only (suppressing dark/light objects)
    weights = np.ones_like(vals)
    coeffs = np.zeros(6, dtype=np.float32)
    for _ in range(4):
        w_sqrt = np.sqrt(weights)[:, None]
        coeffs, _, _, _ = np.linalg.lstsq(design * w_sqrt, vals * w_sqrt[:, 0], rcond=None)
        pred = design @ coeffs
        residual = vals - pred
        # For dark objects on bright background, negative residuals are foreground objects
        fg_like = residual < -6.0 if dark_objects else residual > 6.0
        weights = np.where(fg_like, 0.02, 1.0).astype(np.float32)

    bg_small = (design @ coeffs).reshape(sh, sw)
    bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    bg = np.maximum(bg, 1.0)

    if dark_objects:
        norm = (gray.astype(np.float32) / bg) * 225.0
    else:
        norm = np.clip(gray.astype(np.float32) - bg, 0.0, 255.0)
    return np.clip(norm, 0, 255).astype(np.uint8)


def preprocess_frame(
    bgr_frame: np.ndarray,
    config: PreprocessConfig = PreprocessConfig(),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert a BGR image into:
      - gray: single-channel grayscale image
      - blurred: Gaussian-smoothed grayscale image (after optional lighting normalization/CLAHE)
      - mask: binary image where white (255) = object/particle, black (0) = background
    """
    if bgr_frame is None or bgr_frame.size == 0:
        raise ValueError("Input frame is empty")

    # 1. Grayscale: collapse 3 color channels (B, G, R) into brightness (0..255).
    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
    working = gray

    # 1b. Optional Week 4 illumination normalization & CLAHE contrast enhancement.
    if config.normalize_illumination:
        working = normalize_background_illumination(
            working,
            sigma=config.illumination_sigma,
            dark_objects=config.invert_binary,
        )
    if config.use_clahe:
        clahe = cv2.createCLAHE(clipLimit=max(0.5, config.clahe_clip_limit), tileGridSize=(8, 8))
        working = clahe.apply(working)

    # 2. Gaussian blur: smooth out tiny sensor speckles before thresholding.
    k_blur = _make_odd_at_least(config.blur_kernel, 1)
    blurred = cv2.GaussianBlur(working, (k_blur, k_blur), 0) if k_blur > 1 else working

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
