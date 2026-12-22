"""Image loading and inspection helpers.

Conventions used across the whole package
-----------------------------------------
* Images are NumPy arrays.
* Grayscale images have shape (H, W).
* Colour images have shape (H, W, 3) in **BGR** order (OpenCV's convention),
  because every later stage uses OpenCV functions. Convert with :func:`to_rgb`
  only when you hand an image to matplotlib or another RGB library.
* The original bit depth is kept: 8-bit files load as ``uint8`` (0..255),
  16-bit files (common for scientific cameras) load as ``uint16`` (0..65535).
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import cv2
import numpy as np

PathLike = Union[str, Path]

__all__ = ["load_image", "to_rgb", "to_display_uint8", "image_info"]


def load_image(path: PathLike, as_gray: bool = False) -> np.ndarray:
    """Load an image file into a NumPy array.

    Parameters
    ----------
    path:
        Path to a PNG, JPEG, TIFF, BMP, ... file.
    as_gray:
        If True, colour images are converted to a single channel (H, W).
        Grayscale files are returned unchanged either way.

    Returns
    -------
    np.ndarray
        ``(H, W)`` for grayscale or ``(H, W, 3)`` BGR for colour.
        dtype is ``uint8`` for 8-bit files and ``uint16`` for 16-bit files.
        An alpha channel, if present, is dropped.

    Raises
    ------
    FileNotFoundError
        The path does not exist.
    IsADirectoryError
        The path is a folder, not a file.
    ValueError
        The file exists but is empty or cannot be decoded as an image.
    """
    p = Path(path).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"Image file not found: '{p}' (cwd is '{Path.cwd()}')")
    if p.is_dir():
        raise IsADirectoryError(f"Expected an image file but got a folder: '{p}'")

    # np.fromfile + imdecode instead of cv2.imread: imread silently returns
    # None on failure and cannot open non-ASCII paths on Windows.
    raw = np.fromfile(str(p), dtype=np.uint8)
    if raw.size == 0:
        raise ValueError(f"Image file is empty (0 bytes): '{p}'")

    # IMREAD_UNCHANGED keeps 16-bit depth and grayscale-ness. The default flag
    # (IMREAD_COLOR) would silently convert a 16-bit TIFF to 8-bit BGR.
    img = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(
            f"Could not decode '{p}' as an image. The file may be corrupt or in "
            f"a format OpenCV does not support (suffix: '{p.suffix or 'none'}')."
        )

    img = _normalise_channels(img)

    if as_gray and img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # works for uint8 and uint16
    return img


def _normalise_channels(img: np.ndarray) -> np.ndarray:
    """Return (H, W) or (H, W, 3) BGR, dropping alpha and singleton channels."""
    if img.ndim == 2:
        return img
    if img.ndim == 3:
        channels = img.shape[2]
        if channels == 1:
            return img[:, :, 0]
        if channels == 3:
            return img
        if channels == 4:
            return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    raise ValueError(f"Unsupported image shape {img.shape}; expected (H, W) or (H, W, 3/4).")


def to_rgb(img: np.ndarray) -> np.ndarray:
    """Return a 3-channel RGB copy of ``img`` for display (e.g. ``plt.imshow``).

    * (H, W) grayscale  -> (H, W, 3) with the value repeated in R, G and B
    * (H, W, 3) BGR     -> (H, W, 3) RGB
    * (H, W, 4) BGRA    -> (H, W, 3) RGB

    The dtype is kept. For 16-bit images also call :func:`to_display_uint8`,
    otherwise matplotlib clips values above 255 and the image looks white.
    """
    _check_array(img)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    if img.ndim == 3 and img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if img.ndim == 3 and img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    raise ValueError(f"Cannot convert image of shape {img.shape} to RGB.")


def to_display_uint8(img: np.ndarray, low_pct: float = 0.5, high_pct: float = 99.5) -> np.ndarray:
    """Contrast-stretch any image to ``uint8`` for viewing only.

    Pixels at or below the ``low_pct`` percentile become 0, at or above
    ``high_pct`` become 255. Use this to *look at* 16-bit or float images;
    never measure on the result, because it throws information away.
    """
    _check_array(img)
    lo, hi = np.percentile(img, [low_pct, high_pct])
    if hi <= lo:  # flat image
        return np.zeros(img.shape, dtype=np.uint8)
    out = (img.astype(np.float32) - lo) / (hi - lo)
    return (np.clip(out, 0.0, 1.0) * 255).round().astype(np.uint8)


def image_info(img: np.ndarray) -> dict:
    """Summarise an image: shape, dtype, min, max (plus a few extras).

    Returns
    -------
    dict with keys ``shape``, ``dtype``, ``min``, ``max``, ``height``,
    ``width``, ``channels`` and ``bit_depth`` (bits per channel value).
    """
    _check_array(img)
    if img.size == 0:
        raise ValueError("Image is empty (size 0).")
    return {
        "shape": tuple(img.shape),
        "dtype": str(img.dtype),
        "min": img.min().item(),
        "max": img.max().item(),
        "height": int(img.shape[0]),
        "width": int(img.shape[1]),
        "channels": 1 if img.ndim == 2 else int(img.shape[2]),
        "bit_depth": img.dtype.itemsize * 8,
    }


def _check_array(img: object) -> None:
    if not isinstance(img, np.ndarray):
        raise TypeError(
            f"Expected a NumPy array, got {type(img).__name__}. "
            "Did load_image() fail, or did you pass a file path instead of an image?"
        )
    if img.ndim not in (2, 3):
        raise ValueError(f"Expected a 2D or 3D array, got {img.ndim}D with shape {img.shape}.")
