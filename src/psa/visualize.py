"""Visualisation: draw results on top of the image.

Everything here returns new **RGB** ``uint8`` images (ready for
``plt.imshow`` or Streamlit's ``st.image``) and never changes its input.

Stage 5::

    overlay = draw_overlay(image, contours)                 # coloured outlines + ids
    overlay = draw_overlay(image, contours, labels=False, color=(255, 0, 0))
"""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from .io import _check_array, to_display_uint8

__all__ = ["to_rgb_uint8", "particle_colors", "draw_overlay"]

# 12 well-separated colours (RGB). Neighbouring ids get different colours,
# so touching particles are easy to tell apart.
_PALETTE = np.array(
    [
        (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180),
        (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212), (0, 128, 128), (220, 190, 255),
    ],
    dtype=np.uint8,
)


def to_rgb_uint8(image: np.ndarray, assume_bgr: bool = True) -> np.ndarray:
    """Any 2D/3D image -> ``(H, W, 3)`` ``uint8`` RGB for drawing.

    Grey images are repeated into 3 channels. 16-bit and float images are
    contrast-stretched with :func:`psa.io.to_display_uint8`. Colour images
    are assumed to be BGR (what :func:`psa.io.load_image` returns) unless
    ``assume_bgr=False``.
    """
    _check_array(image)
    img = image
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[:, :, 0]
    if img.dtype != np.uint8:
        img = to_display_uint8(img)
    if img.ndim == 2:
        return np.dstack([img, img, img])
    if img.shape[2] == 4:
        img = img[:, :, :3]
    return img[:, :, ::-1].copy() if assume_bgr else img.copy()


def particle_colors(n: int) -> np.ndarray:
    """``(n, 3)`` ``uint8`` RGB colours, one per particle id 1..n (cycles through 12)."""
    return _PALETTE[np.arange(max(int(n), 0)) % len(_PALETTE)]


def draw_overlay(
    image: np.ndarray,
    contours: Sequence[np.ndarray],
    labels: bool = True,
    color: tuple[int, int, int] | None = None,
    thickness: int = 1,
    font_scale: float | None = None,
    assume_bgr: bool = True,
) -> np.ndarray:
    """Outline every particle on the image and (optionally) write its id.

    Parameters
    ----------
    image:
        The image to draw on (grey, BGR colour, 8- or 16-bit). Usually the
        original image, so you judge the outlines against what the camera saw.
    contours:
        From :func:`psa.measure.find_particles`; ``contours[i]`` gets id ``i + 1``.
    labels:
        Write each particle's id at its centre (the same id as the table row).
    color:
        One RGB colour for all outlines, or ``None`` for a different colour
        per particle.
    thickness:
        Outline width in pixels. 1 shows exactly where the boundary pixels
        are; use 2-3 on large images.
    font_scale:
        Text size; ``None`` scales it with the image size.
    """
    out = to_rgb_uint8(image, assume_bgr=assume_bgr)
    if not contours:
        return out
    colors = particle_colors(len(contours))
    for i, c in enumerate(contours):
        col = tuple(int(v) for v in (color if color is not None else colors[i]))
        cv2.drawContours(out, [c], -1, col, int(thickness), lineType=cv2.LINE_8)
    if labels:
        h, w = out.shape[:2]
        fs = font_scale if font_scale is not None else max(0.3, min(h, w) / 1400)
        for i, c in enumerate(contours):
            m = cv2.moments(c)
            if m["m00"] > 0:
                x, y = m["m10"] / m["m00"], m["m01"] / m["m00"]
            else:
                x, y = c.reshape(-1, 2).mean(0)
            text = str(i + 1)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
            org = (int(x - tw / 2), int(y + th / 2))
            # dark outline under white text: readable on any background
            cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
    return out
