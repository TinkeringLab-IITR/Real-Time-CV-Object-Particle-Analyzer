"""Step 1: turn a photo into a clean binary mask (255 = particle, 0 = background)."""
import cv2
import numpy as np

from .config import Config


def to_gray(img: np.ndarray) -> np.ndarray:
    """BGR / BGRA / gray -> uint8 gray."""
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _odd(k: int) -> int:
    k = max(1, int(k))
    return k if k % 2 == 1 else k + 1


def _candidates(gray: np.ndarray, cfg: Config):
    """Return (dark_mask, light_mask): the foreground if particles are darker / lighter than the background."""
    if cfg.threshold == "adaptive":
        block = max(3, _odd(cfg.adaptive_block))
        dark = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY_INV, block, cfg.adaptive_c)
        light = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY, block, -cfg.adaptive_c)
    else:
        _, light = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        dark = 255 - light
    return dark, light


def make_mask(img: np.ndarray, cfg: Config) -> np.ndarray:
    gray = to_gray(img)
    if cfg.blur_ksize > 1:
        k = _odd(cfg.blur_ksize)
        gray = cv2.GaussianBlur(gray, (k, k), 0)

    dark, light = _candidates(gray, cfg)
    if cfg.polarity == "dark":
        mask = dark
    elif cfg.polarity == "light":
        mask = light
    else:
        # auto: particles are normally the minority of the picture, so keep the polarity with less white
        mask = dark if np.count_nonzero(dark) <= np.count_nonzero(light) else light

    if cfg.open_iter > 0:                                   # opening removes specks
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=cfg.open_iter)

    # fill holes: redraw every outer contour as a solid shape
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, cnts, -1, 255, thickness=cv2.FILLED)
    return filled