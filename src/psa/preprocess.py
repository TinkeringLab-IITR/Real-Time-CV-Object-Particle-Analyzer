"""Pre-processing: clean up a raw particle image before segmentation.

A typical chain is::

    gray -> denoise -> correct_background -> enhance_contrast

and :func:`preprocess` runs that chain from a plain ``dict`` of parameters, so
the same settings can be saved as JSON and reused on every image of a batch.

Conventions (same as :mod:`psa.io`)
-----------------------------------
* Colour images are **BGR** ``(H, W, 3)``; grayscale images are ``(H, W)``.
* Every function returns a **new** array with the **same dtype** it was given
  (``uint8`` stays ``uint8``, ``uint16`` stays ``uint16``). Only
  :func:`to_gray` changes the shape. Nothing is silently squashed to 8-bit.
* Internally maths is done in ``float32`` to avoid ``uint8`` wrap-around, and
  results are rounded and clipped back to the input range.
* Bad arguments raise ``ValueError`` / ``TypeError`` with a message that says
  what was expected and how to fix it.
"""

from __future__ import annotations

import copy
import difflib
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from .io import _check_array

__all__ = [
    "to_gray",
    "denoise",
    "enhance_contrast",
    "correct_background",
    "preprocess",
    "DEFAULT_CONFIG",
    "PIPELINE_ORDER",
]

DENOISE_METHODS = ("gaussian", "median", "bilateral")
CONTRAST_METHODS = ("clahe", "equalize", "stretch")
BACKGROUND_METHODS = ("opening", "blur")
BACKGROUND_MODES = ("subtract", "divide")
PARTICLE_POLARITIES = ("bright", "dark")

# The order in which preprocess() runs the steps. Fixed on purpose:
#  * denoise before contrast, because CLAHE/equalisation amplify noise;
#  * background before contrast, because a global histogram is meaningless
#    while one corner of the image is twice as bright as the other.
PIPELINE_ORDER = ("gray", "denoise", "background", "contrast")

DEFAULT_CONFIG: dict[str, Any] = {
    "gray": True,
    "denoise": {"method": "median", "ksize": 5},
    "background": {"method": "opening", "kernel_size": 101, "particles": "bright", "mode": "subtract"},
    "contrast": {"method": "clahe", "clip_limit": 2.0, "tile_grid_size": (8, 8)},
}


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _dtype_range(dtype: np.dtype) -> tuple[float, float]:
    """(min, max) value an image of this dtype is expected to use."""
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return float(info.min), float(info.max)
    return 0.0, 1.0  # float images are 0..1 by convention


def _restore_dtype(out: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Round/clip a float32 result back into ``dtype``."""
    lo, hi = _dtype_range(dtype)
    if np.issubdtype(dtype, np.integer):
        return np.clip(np.rint(out), lo, hi).astype(dtype)
    return out.astype(dtype)  # floats are not clipped: keep negative/over-range info


def _check_supported_dtype(img: np.ndarray, fn: str) -> None:
    if img.dtype not in (np.uint8, np.uint16, np.float32, np.float64):
        raise TypeError(
            f"{fn}: unsupported dtype {img.dtype}. Use uint8, uint16 or float32 "
            "(for example img.astype(np.float32))."
        )


def _check_image(img: object, fn: str) -> None:
    _check_array(img)
    assert isinstance(img, np.ndarray)
    if img.ndim == 3 and img.shape[2] not in (3, 4):
        raise ValueError(f"{fn}: expected (H, W) or (H, W, 3) BGR, got shape {img.shape}.")
    if img.size == 0:
        raise ValueError(f"{fn}: image is empty (size 0).")
    _check_supported_dtype(img, fn)


def _odd_ksize(value: int, name: str, minimum: int = 3) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an int, got {type(value).__name__} ({value!r}).")
    value = int(value)
    if value < minimum or value % 2 == 0:
        raise ValueError(
            f"{name} must be an odd integer >= {minimum} (so the kernel has a centre pixel), "
            f"got {value}. Try {max(minimum, value + 1 if value % 2 == 0 else minimum)}."
        )
    return value


def _check_choice(value: str, options: Sequence[str], name: str) -> str:
    if value not in options:
        hint = difflib.get_close_matches(str(value), options, n=1)
        extra = f" Did you mean '{hint[0]}'?" if hint else ""
        raise ValueError(f"Unknown {name} '{value}'. Choose one of {list(options)}.{extra}")
    return value


# ---------------------------------------------------------------------------
# public functions
# ---------------------------------------------------------------------------

def to_gray(img: np.ndarray) -> np.ndarray:
    """Return a single-channel ``(H, W)`` copy of ``img``, keeping its dtype.

    * ``(H, W)``      -> copied unchanged
    * ``(H, W, 3)``   BGR  -> weighted sum 0.114 B + 0.587 G + 0.299 R
    * ``(H, W, 4)``   BGRA -> alpha dropped, then as above

    The weights follow human brightness perception (green looks brightest).
    """
    _check_image(img, "to_gray")
    if img.ndim == 2:
        return img.copy()
    work = img.astype(np.float32) if img.dtype == np.float64 else img
    code = cv2.COLOR_BGR2GRAY if img.shape[2] == 3 else cv2.COLOR_BGRA2GRAY
    return cv2.cvtColor(work, code).astype(img.dtype, copy=False)


def denoise(
    img: np.ndarray,
    method: str = "gaussian",
    ksize: int = 5,
    sigma: float = 0.0,
    d: int = 9,
    sigma_color: float | None = None,
    sigma_space: float = 5.0,
) -> np.ndarray:
    """Reduce noise with a Gaussian, median or bilateral filter.

    Parameters
    ----------
    method:
        ``"gaussian"``  weighted average, smooth and fast; blurs edges a bit.
        ``"median"``    middle value of the window; best for salt-and-pepper
        (isolated black/white pixels) and keeps edges sharp.
        ``"bilateral"`` average of neighbours that are close in *position and
        brightness*; edge-preserving but much slower.
    ksize:
        Window size (odd, >= 3) for gaussian and median.
    sigma:
        Gaussian standard deviation in pixels. ``0`` lets OpenCV derive it
        from ``ksize`` (``0.3*((ksize-1)*0.5 - 1) + 0.8``, i.e. 1.1 for 5).
    d:
        Bilateral neighbourhood diameter in pixels (odd recommended; 5..9).
    sigma_color:
        Bilateral range sigma in the image's own units: neighbours whose
        brightness differs by much more than this are ignored. ``None`` means
        10 % of the dtype's range (25.5 for uint8, 6553.5 for uint16, 0.1 for
        float).
    sigma_space:
        Bilateral spatial sigma in pixels.

    Returns the filtered image, same shape and dtype.
    """
    _check_image(img, "denoise")
    _check_choice(method, DENOISE_METHODS, "denoise method")
    dtype = img.dtype
    work = img.astype(np.float32) if dtype == np.float64 else img

    if method == "gaussian":
        k = _odd_ksize(ksize, "ksize")
        if sigma < 0:
            raise ValueError(f"sigma must be >= 0 (0 = automatic), got {sigma}.")
        out = cv2.GaussianBlur(work, (k, k), sigmaX=float(sigma), sigmaY=float(sigma),
                               borderType=cv2.BORDER_REFLECT)
        return out.astype(dtype, copy=False)

    if method == "median":
        k = _odd_ksize(ksize, "ksize")
        if work.dtype != np.uint8 and k > 5:
            raise ValueError(
                f"OpenCV's median filter supports ksize > 5 only for uint8 images "
                f"(got {img.dtype}, ksize={k}). Use ksize=3 or 5, or method='gaussian'/'bilateral'."
            )
        return cv2.medianBlur(work, k).astype(dtype, copy=False)

    # bilateral
    if not isinstance(d, (int, np.integer)) or d < 1:
        raise ValueError(f"d (bilateral diameter) must be a positive int, got {d!r}.")
    if sigma_space <= 0:
        raise ValueError(f"sigma_space must be > 0, got {sigma_space}.")
    lo, hi = _dtype_range(dtype)
    if sigma_color is None:
        sigma_color = 0.1 * (hi - lo)
    if sigma_color <= 0:
        raise ValueError(f"sigma_color must be > 0, got {sigma_color}.")
    if work.ndim == 3 and work.shape[2] == 4:
        raise ValueError("bilateral filter needs 1 or 3 channels; drop alpha first (to_gray or io.load_image).")
    # cv2.bilateralFilter accepts uint8 and float32 only, so uint16 goes via float32.
    src = work if work.dtype in (np.uint8, np.float32) else work.astype(np.float32)
    out = cv2.bilateralFilter(src, int(d), float(sigma_color), float(sigma_space),
                              borderType=cv2.BORDER_REFLECT)
    return _restore_dtype(out.astype(np.float32), dtype) if src.dtype != dtype else out


def _equalize_numpy(gray: np.ndarray) -> np.ndarray:
    """Histogram equalisation for any unsigned integer image (uint8 or uint16).

    Same formula as ``cv2.equalizeHist``: build the cumulative histogram (CDF)
    and map each grey level v to ``round((cdf[v] - cdf_min) / (N - cdf_min) * max)``.
    """
    max_val = int(np.iinfo(gray.dtype).max)
    hist = np.bincount(gray.ravel(), minlength=max_val + 1)
    cdf = np.cumsum(hist)
    cdf_min = cdf[np.nonzero(hist)[0][0]]
    total = gray.size
    if total == cdf_min:  # a flat image has nothing to stretch
        return gray.copy()
    lut = np.rint((cdf - cdf_min) / (total - cdf_min) * max_val)
    lut = np.clip(lut, 0, max_val).astype(gray.dtype)
    return lut[gray]


def enhance_contrast(
    img: np.ndarray,
    method: str = "clahe",
    clip_limit: float = 2.0,
    tile_grid_size: Sequence[int] = (8, 8),
    low_pct: float = 1.0,
    high_pct: float = 99.0,
) -> np.ndarray:
    """Increase contrast with CLAHE, global histogram equalisation or a stretch.

    Parameters
    ----------
    method:
        ``"clahe"``    Contrast Limited Adaptive Histogram Equalisation: one
        equalisation per tile, with the histogram clipped at ``clip_limit`` so
        noise in flat areas is not blown up. Good default for uneven images.
        ``"equalize"`` one global equalisation (flattens the whole histogram).
        ``"stretch"``  linear: the ``low_pct`` percentile becomes black and the
        ``high_pct`` percentile white. Keeps the histogram's shape.
    clip_limit:
        CLAHE only. Higher = stronger contrast and more noise. 1.0 is almost
        no change; 2..4 is typical.
    tile_grid_size:
        CLAHE only. (columns, rows) of tiles. Each tile should be a few
        particles wide.

    ``clahe`` and ``equalize`` need ``uint8`` or ``uint16`` input (they work on
    integer grey levels). Colour ``uint8`` images are processed on the
    lightness channel (L of Lab) so colours do not shift. ``stretch`` works
    on any dtype and on colour (same limits for all channels).
    """
    _check_image(img, "enhance_contrast")
    _check_choice(method, CONTRAST_METHODS, "contrast method")
    if img.ndim == 3 and img.shape[2] == 4:
        raise ValueError("enhance_contrast expects (H, W) or (H, W, 3); drop alpha first.")

    if method == "stretch":
        if not 0 <= low_pct < high_pct <= 100:
            raise ValueError(f"Need 0 <= low_pct < high_pct <= 100, got {low_pct}, {high_pct}.")
        lo_v, hi_v = np.percentile(img, [low_pct, high_pct])
        if hi_v <= lo_v:
            return img.copy()
        dlo, dhi = _dtype_range(img.dtype)
        out = (img.astype(np.float32) - lo_v) / (hi_v - lo_v) * (dhi - dlo) + dlo
        out = np.clip(out, dlo, dhi)
        return _restore_dtype(out, img.dtype)

    if img.dtype not in (np.uint8, np.uint16):
        raise TypeError(
            f"method='{method}' needs a uint8 or uint16 image, got {img.dtype}. "
            "Convert first, e.g. (img * 255).round().astype(np.uint8), or use method='stretch'."
        )

    if method == "clahe":
        if clip_limit <= 0:
            raise ValueError(f"clip_limit must be > 0, got {clip_limit}.")
        try:
            tiles = tuple(int(t) for t in tile_grid_size)
        except TypeError:
            raise TypeError(f"tile_grid_size must be two ints like (8, 8), got {tile_grid_size!r}.") from None
        if len(tiles) != 2 or min(tiles) < 1:
            raise ValueError(f"tile_grid_size must be two positive ints like (8, 8), got {tile_grid_size!r}.")
        clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tiles)
        op = clahe.apply
    else:
        op = cv2.equalizeHist if img.dtype == np.uint8 else _equalize_numpy

    if img.ndim == 2:
        return op(img)

    # colour: equalise only the lightness so hues stay put
    if img.dtype != np.uint8:
        raise ValueError(
            f"method='{method}' on a colour image needs uint8 (got {img.dtype}). "
            "Particle analysis usually runs on gray: call to_gray(img) first."
        )
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = op(np.ascontiguousarray(lab[:, :, 0]))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def correct_background(
    img: np.ndarray,
    kernel_size: int = 101,
    method: str = "opening",
    particles: str = "bright",
    mode: str = "subtract",
    return_background: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Flatten uneven illumination (vignetting, gradients, shading).

    Step 1 estimates the background, i.e. the image with the particles removed:

    * ``method="opening"`` (rolling-ball idea): a morphological opening with a
      disc of diameter ``kernel_size`` removes every bright feature smaller
      than the disc and keeps the slowly varying floor. For dark particles on
      a bright background (``particles="dark"``) a closing is used instead.
      ``kernel_size`` must be **larger than the biggest particle**.
    * ``method="blur"``: a very large Gaussian blur (``kernel_size`` wide).
      Fast and smooth, but particles leak into the estimate, which causes
      dark/bright halos around big or dense particles.

    Step 2 removes it, then adds back the mean background level so the result
    keeps the original brightness, polarity and dtype:

    * ``mode="subtract"``: ``img - bg + mean(bg)``, for additive offsets.
    * ``mode="divide"``:   ``img / bg * mean(bg)``, for multiplicative
      shading such as lens vignetting (the physically correct model when the
      light source, not an offset, is uneven).

    Set ``return_background=True`` to also get the estimate (for plotting).
    """
    _check_image(img, "correct_background")
    _check_choice(method, BACKGROUND_METHODS, "background method")
    _check_choice(particles, PARTICLE_POLARITIES, "particles polarity")
    _check_choice(mode, BACKGROUND_MODES, "background mode")
    k = _odd_ksize(kernel_size, "kernel_size")
    if k > min(img.shape[:2]):
        raise ValueError(
            f"kernel_size={k} is larger than the image ({img.shape[1]}x{img.shape[0]}). "
            "Use something a bit bigger than the largest particle."
        )
    dtype = img.dtype
    work = img.astype(np.float32)

    if method == "opening":
        # Pre-smooth first: an opening starts with a minimum filter, which on a
        # noisy image finds the darkest *noise* pixel, not the background level
        # (ImageJ's rolling ball does the same 'smoothing' step).
        smooth = cv2.GaussianBlur(work, (0, 0), sigmaX=2.0, borderType=cv2.BORDER_REFLECT)
        disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        op = cv2.MORPH_OPEN if particles == "bright" else cv2.MORPH_CLOSE
        bg = cv2.morphologyEx(smooth, op, disc, borderType=cv2.BORDER_REFLECT)
        # the opened image is blocky (flat plateaus); a light blur makes it smooth
        bg = cv2.GaussianBlur(bg, (0, 0), sigmaX=k / 6, borderType=cv2.BORDER_REFLECT)
    else:
        bg = cv2.GaussianBlur(work, (k, k), sigmaX=0, borderType=cv2.BORDER_REFLECT)

    level = bg.mean(axis=(0, 1))  # per channel for colour
    if mode == "subtract":
        out = work - bg + level
    else:
        eps = 1e-6 if not np.issubdtype(dtype, np.integer) else 1.0
        out = work / np.maximum(bg, eps) * level

    result = _restore_dtype(out, dtype)
    if return_background:
        return result, _restore_dtype(bg, dtype)
    return result


# ---------------------------------------------------------------------------
# the pipeline
# ---------------------------------------------------------------------------

_STEP_FUNCS = {
    "denoise": denoise,
    "background": correct_background,
    "contrast": enhance_contrast,
}


def _validate_config(config: Mapping[str, Any]) -> None:
    if not isinstance(config, Mapping):
        raise TypeError(f"config must be a dict, got {type(config).__name__}.")
    for key in config:
        if key not in PIPELINE_ORDER:
            hint = difflib.get_close_matches(str(key), PIPELINE_ORDER, n=1)
            extra = f" Did you mean '{hint[0]}'?" if hint else ""
            raise ValueError(f"Unknown config step '{key}'. Valid steps: {list(PIPELINE_ORDER)}.{extra}")
    for key, params in config.items():
        if key == "gray":
            if not isinstance(params, bool):
                raise TypeError(f"config['gray'] must be True or False, got {params!r}.")
        elif params not in (None, False) and not isinstance(params, Mapping):
            raise TypeError(
                f"config['{key}'] must be a dict of parameters, or None/False to skip, got {params!r}."
            )


def preprocess(
    img: np.ndarray,
    config: Mapping[str, Any] | None = None,
    return_steps: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, np.ndarray]]:
    """Run gray -> denoise -> background -> contrast from a parameter dict.

    ``config`` keys (all optional; a missing key or ``None``/``False`` skips
    that step, ``gray`` defaults to False when you pass your own config)::

        {
            "gray": True,
            "denoise":    {"method": "median", "ksize": 5},
            "background": {"method": "opening", "kernel_size": 101, "particles": "bright"},
            "contrast":   {"method": "clahe", "clip_limit": 2.0, "tile_grid_size": [8, 8]},
        }

    Each sub-dict is passed as keyword arguments to :func:`denoise`,
    :func:`correct_background` or :func:`enhance_contrast`. The config is plain
    JSON-compatible data, so you can ``json.dump`` it next to your results.

    ``config=None`` uses :data:`DEFAULT_CONFIG`. With ``return_steps=True`` the
    function returns ``(result, steps)`` where ``steps`` maps ``"input"`` and
    every step that ran to its output image.
    """
    _check_image(img, "preprocess")
    cfg = copy.deepcopy(DEFAULT_CONFIG if config is None else dict(config))
    _validate_config(cfg)

    steps: dict[str, np.ndarray] = {"input": img}
    out = img
    for name in PIPELINE_ORDER:
        params = cfg.get(name)
        if name == "gray":
            if params:
                out = to_gray(out)
                steps["gray"] = out
            continue
        if not params:
            continue
        params = dict(params)
        params.pop("return_background", None)
        try:
            out = _STEP_FUNCS[name](out, **params)
        except TypeError as e:
            if "unexpected keyword" in str(e):
                raise TypeError(f"config['{name}']: {e}") from None
            raise
        steps[name] = out

    return (out, steps) if return_steps else out
