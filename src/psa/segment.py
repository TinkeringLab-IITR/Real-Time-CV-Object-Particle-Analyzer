"""Segmentation: turn a (pre-processed) grey image into a binary particle mask.

The one function most users need is :func:`threshold`::

    mask, t = threshold(img)                                # Otsu, bright particles
    mask, t = threshold(img, "triangle")                    # few particles, skewed histogram
    mask, t = threshold(img, "adaptive", block_size=101, C=8)   # uneven lighting (t is None)
    mask, t = threshold(img, "manual", value=120)           # you pick T
    mask, t = threshold(img, invert=True)                   # dark particles on a light background

Stage 4 adds morphological clean-up of that mask::

    mask = clean_mask(mask, open_ksize=3, close_ksize=5)    # remove specks, seal gaps
    mask = remove_small_objects(mask, min_area_px=20)       # drop blobs below 20 px
    mask = refine_mask(mask)                                # open -> close -> fill -> size filter -> border

Conventions
-----------
* Input is a single-channel ``(H, W)`` image: ``uint8``, ``uint16`` or float
  (float images are expected in 0..1 but any range works). Colour images are
  refused with a hint to call :func:`psa.preprocess.to_gray` first.
* A **mask** is ``uint8`` with exactly two values: **255 = particle**,
  **0 = background**. 255 (not 1) so it can be saved as a PNG and viewed
  directly, and because that is what OpenCV's contour and morphology
  functions expect.
* A threshold ``T`` is in the image's own units (0..255 for uint8,
  0..65535 for uint16). The rule is **particle if pixel > T** (OpenCV's
  ``THRESH_BINARY``); with ``invert=True`` it becomes **particle if pixel <= T**.
* The histogram methods (Otsu, triangle) are written out in NumPy so you can
  read the maths. For ``uint8`` they give exactly the same ``T`` as
  ``cv2.threshold`` (the tests check this), and unlike OpenCV they also work
  on ``uint16`` and float images.
"""

from __future__ import annotations

import difflib
from typing import Any

import cv2
import numpy as np

from .io import _check_array

__all__ = [
    "threshold",
    "otsu_threshold",
    "triangle_threshold",
    "between_class_variance",
    "local_threshold_map",
    "guess_invert",
    "fill_holes",
    "clear_border",
    "mask_iou",
    "METHODS",
    # stage 4: morphology
    "make_kernel",
    "morph",
    "clean_mask",
    "remove_small_objects",
    "count_components",
    "refine_mask",
    "KERNEL_SHAPES",
    "MORPH_OPS",
    "REFINE_DEFAULTS",
]

METHODS = ("otsu", "triangle", "adaptive", "manual")
ADAPTIVE_METHODS = ("mean", "gaussian")

# which keyword arguments each method accepts through threshold(**params)
_METHOD_PARAMS: dict[str, tuple[str, ...]] = {
    "otsu": ("bins",),
    "triangle": ("bins",),
    "adaptive": ("block_size", "C", "adaptive_method"),
    "manual": ("value",),
}


# ---------------------------------------------------------------------------
# input checks and the histogram
# ---------------------------------------------------------------------------

def _check_gray(img: object, fn: str) -> np.ndarray:
    _check_array(img)
    assert isinstance(img, np.ndarray)
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[:, :, 0]
    if img.ndim != 2:
        raise ValueError(
            f"{fn}: expected a single-channel (H, W) image, got shape {img.shape}. "
            "Convert colour images first: from psa.preprocess import to_gray; img = to_gray(img)."
        )
    if img.size == 0:
        raise ValueError(f"{fn}: image is empty (size 0).")
    if img.dtype not in (np.uint8, np.uint16, np.float32, np.float64):
        raise TypeError(f"{fn}: unsupported dtype {img.dtype}. Use uint8, uint16 or float32.")
    if not np.issubdtype(img.dtype, np.integer) and not np.isfinite(img).all():
        raise ValueError(f"{fn}: image contains NaN or inf values; fix them first (np.nan_to_num).")
    return img


def _histogram(img: np.ndarray, bins: int | None) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(counts, upper)``: pixel count per bin and each bin's upper edge.

    Integer images get one bin per grey level (256 for uint8, 65536 for
    uint16), so bin ``t`` *is* grey level ``t`` and its "upper edge" is ``t``
    itself. Float images get ``bins`` equal bins (default 256) between the
    image's min and max.
    """
    if np.issubdtype(img.dtype, np.integer):
        if bins is not None:
            raise ValueError(
                f"bins only applies to float images; {img.dtype} uses one bin per grey level."
            )
        n = int(np.iinfo(img.dtype).max) + 1
        counts = np.bincount(img.ravel(), minlength=n).astype(np.float64)
        return counts, np.arange(n, dtype=np.float64)
    bins = 256 if bins is None else bins
    if isinstance(bins, bool) or not isinstance(bins, (int, np.integer)) or bins < 2:
        raise ValueError(f"bins must be an int >= 2, got {bins!r}.")
    lo, hi = float(img.min()), float(img.max())
    if hi == lo:
        hi = lo + 1e-12  # flat image: a single tiny bin range
    counts, edges = np.histogram(img, bins=int(bins), range=(lo, hi))
    return counts.astype(np.float64), edges[1:]


def _as_number(value: float, dtype: np.dtype) -> int | float:
    return int(round(value)) if np.issubdtype(dtype, np.integer) else float(value)


# ---------------------------------------------------------------------------
# Otsu
# ---------------------------------------------------------------------------

def between_class_variance(hist: np.ndarray) -> np.ndarray:
    """Otsu's score for every possible split of a histogram.

    For a split after bin ``t`` (class 0 = bins ``0..t``, class 1 = the rest)::

        w0 = fraction of pixels in class 0        w1 = 1 - w0
        mu0 = mean bin index of class 0          mu1 = mean of class 1
        sigma_b^2(t) = w0 * w1 * (mu0 - mu1)^2

    Computed for all ``t`` at once with cumulative sums, using the equivalent
    form ``(mu_T * w0 - mu(t))^2 / (w0 * w1)`` where ``mu(t)`` is the
    cumulative first moment and ``mu_T`` the mean of the whole image. Splits
    with an empty class get 0. Otsu's threshold is the ``t`` with the largest
    value (``np.argmax``, so the first one on a tie, like OpenCV).
    """
    h = np.asarray(hist, dtype=np.float64)
    if h.ndim != 1 or h.size < 2:
        raise ValueError(f"hist must be a 1D array with at least 2 bins, got shape {h.shape}.")
    total = h.sum()
    if total <= 0:
        return np.zeros_like(h)
    p = h / total                       # probability of each level
    levels = np.arange(h.size, dtype=np.float64)
    w0 = np.cumsum(p)                   # weight of class 0 for every t
    mu = np.cumsum(p * levels)          # first moment of class 0 for every t
    mu_t = mu[-1]                       # global mean
    w1 = 1.0 - w0
    with np.errstate(divide="ignore", invalid="ignore"):
        sb = (mu_t * w0 - mu) ** 2 / (w0 * w1)
    eps = 1e-12
    sb[(w0 < eps) | (w1 < eps)] = 0.0   # one class empty: not a real split
    return np.nan_to_num(sb, nan=0.0, posinf=0.0)


def otsu_threshold(img: np.ndarray, bins: int | None = None) -> int | float:
    """Otsu's threshold of a grey image, in the image's units.

    Pixels ``> T`` form one class and pixels ``<= T`` the other, chosen so the
    two classes are as far apart (and as tight) as possible. Works best when
    the histogram has two humps. ``bins`` is for float images only.
    """
    img = _check_gray(img, "otsu_threshold")
    counts, upper = _histogram(img, bins)
    t = int(np.argmax(between_class_variance(counts)))
    return _as_number(upper[t], img.dtype)


# ---------------------------------------------------------------------------
# Triangle
# ---------------------------------------------------------------------------

def _triangle_index(hist: np.ndarray) -> int:
    """Zack's triangle method on a histogram; returns a bin index.

    Same steps (and same answer) as OpenCV's ``THRESH_TRIANGLE``:

    1. find the tallest bin (the peak) and the first/last non-empty bins;
    2. take the end that is **farther** from the peak (the long tail),
       mirroring the histogram if that tail is on the right;
    3. draw a straight line from the peak to that end;
    4. the threshold is the bin whose top is farthest **below** that line
       (the "knee" where the peak's slope runs out), shifted one bin toward
       the tail.
    """
    h = np.asarray(hist, dtype=np.float64)
    n = h.size
    nz = np.nonzero(h)[0]
    if nz.size == 0:
        return 0
    left, right = int(nz[0]), int(nz[-1])
    if left > 0:
        left -= 1
    if right < n - 1:
        right += 1
    peak = int(np.argmax(h))
    flipped = peak - left < right - peak  # long tail on the right: mirror it
    if flipped:
        h = h[::-1]
        left = n - 1 - right
        peak = n - 1 - peak
    if peak <= left:  # degenerate (a single grey level)
        t = left
    else:
        i = np.arange(left + 1, peak + 1)
        # line from (left, 0) to (peak, h[peak]); for bin i the quantity
        # h[peak]*i - (peak-left)*h[i] is proportional to how far the
        # histogram top lies below that line (constant terms dropped)
        dist = h[peak] * i + (left - peak) * h[i]
        best = int(np.argmax(dist))
        t = int(i[best]) if dist[best] > 0 else left
    t -= 1
    return n - 1 - t if flipped else t


def triangle_threshold(img: np.ndarray, bins: int | None = None) -> int | float:
    """Triangle threshold of a grey image, in the image's units.

    Made for **skewed** histograms: one big peak (usually background) and a
    long, low tail (a few particles). ``bins`` is for float images only.
    """
    img = _check_gray(img, "triangle_threshold")
    counts, upper = _histogram(img, bins)
    t = int(np.clip(_triangle_index(counts), 0, counts.size - 1))
    return _as_number(upper[t], img.dtype)


# ---------------------------------------------------------------------------
# Adaptive (local) threshold
# ---------------------------------------------------------------------------

def _default_c(dtype: np.dtype) -> float:
    if np.issubdtype(dtype, np.integer):
        return 0.02 * float(np.iinfo(dtype).max)  # 5.1 grey levels for uint8
    return 0.02


def local_threshold_map(
    img: np.ndarray,
    block_size: int = 51,
    C: float | None = None,
    adaptive_method: str = "gaussian",
    invert: bool = False,
) -> np.ndarray:
    """The per-pixel threshold surface used by ``threshold(method="adaptive")``.

    ``T(x, y) = local_mean(x, y) + C`` for bright particles, or
    ``local_mean(x, y) - C`` with ``invert=True`` (dark particles), where the
    local mean is taken over a ``block_size`` x ``block_size`` window:

    * ``adaptive_method="mean"``: plain box average, every neighbour counts the same;
    * ``adaptive_method="gaussian"``: Gaussian-weighted, nearer pixels count
      more (sigma = ``0.3*((block_size-1)*0.5 - 1) + 0.8``, OpenCV's rule).

    ``C`` is how much a pixel must stand out from its surroundings, in the
    image's units; ``None`` means 2 % of the range (5.1 for uint8).
    Returns a float32 array the size of the image.
    """
    img = _check_gray(img, "local_threshold_map")
    if isinstance(block_size, bool) or not isinstance(block_size, (int, np.integer)):
        raise TypeError(f"block_size must be an int, got {type(block_size).__name__} ({block_size!r}).")
    block_size = int(block_size)
    if block_size < 3 or block_size % 2 == 0:
        raise ValueError(
            f"block_size must be an odd integer >= 3 (the window needs a centre pixel), got {block_size}. "
            f"Try {max(3, block_size + 1)}."
        )
    if adaptive_method not in ADAPTIVE_METHODS:
        hint = difflib.get_close_matches(str(adaptive_method), ADAPTIVE_METHODS, n=1)
        extra = f" Did you mean '{hint[0]}'?" if hint else ""
        raise ValueError(f"Unknown adaptive_method '{adaptive_method}'. Choose one of {list(ADAPTIVE_METHODS)}.{extra}")
    c = _default_c(img.dtype) if C is None else float(C)

    # uint8 is filtered as uint8 (OpenCV rounds the local mean to a whole grey
    # level), so for uint8 the mask matches cv2.adaptiveThreshold: exactly for
    # "mean" with a whole-number C, and on all but ~0.1 % of pixels for
    # "gaussian". Other dtypes are filtered in float32.
    src = img if img.dtype == np.uint8 else img.astype(np.float32)
    border = cv2.BORDER_REPLICATE | cv2.BORDER_ISOLATED  # same edge rule as cv2.adaptiveThreshold
    if adaptive_method == "mean":
        local = cv2.boxFilter(src, -1, (block_size, block_size), normalize=True, borderType=border)
    else:
        local = cv2.GaussianBlur(src, (block_size, block_size), 0, borderType=border)
    local = local.astype(np.float32)
    return local - c if invert else local + c


# ---------------------------------------------------------------------------
# the main entry point
# ---------------------------------------------------------------------------

def _to_mask(fg: np.ndarray) -> np.ndarray:
    return np.where(fg, np.uint8(255), np.uint8(0)).astype(np.uint8)


def threshold(
    img: np.ndarray,
    method: str = "otsu",
    invert: bool = False,
    **params: Any,
) -> tuple[np.ndarray, int | float | None]:
    """Segment a grey image into a binary mask.

    Parameters
    ----------
    img:
        ``(H, W)`` grey image, ``uint8``, ``uint16`` or float. Usually the
        output of :func:`psa.preprocess.preprocess`.
    method:
        ``"otsu"``     automatic global T that best separates two humps of the histogram.
        ``"triangle"`` automatic global T at the foot of the main (background)
        peak; for few particles / skewed histograms.
        ``"adaptive"`` a different T for every pixel from its neighbourhood;
        for uneven lighting. Returns ``None`` as the threshold value.
        ``"manual"``   you give ``value=T``.
    invert:
        ``False`` (default): particles are **brighter** than the background
        (particle = pixel > T). ``True``: particles are **darker** (particle =
        pixel <= T), e.g. bright-field microscopy or powder on white paper.
        Either way the returned mask has particles = 255.
    **params:
        ``otsu`` / ``triangle``: ``bins`` (float images only, default 256).
        ``adaptive``: ``block_size`` (odd, default 51; make it 2-3x the
        largest particle diameter), ``C`` (how much a particle must stand out
        from its local mean, image units, default 2 % of range),
        ``adaptive_method`` (``"gaussian"`` default or ``"mean"``).
        ``manual``: ``value`` (required).

    Returns
    -------
    (mask, T)
        ``mask``: ``uint8`` ``(H, W)`` with values 0 and 255 only.
        ``T``: the global threshold (int for integer images, float for float
        images), or ``None`` for ``"adaptive"``.

    Note on ``C`` for adaptive: in ``cv2.adaptiveThreshold`` the rule is
    ``pixel > mean - C``, so bright objects need a *negative* C there. Here C
    always means "stands out by more than C" in the direction set by
    ``invert``, so a positive C is always the stricter setting.
    """
    if method not in METHODS:
        hint = difflib.get_close_matches(str(method), METHODS, n=1)
        extra = f" Did you mean '{hint[0]}'?" if hint else ""
        raise ValueError(f"Unknown threshold method '{method}'. Choose one of {list(METHODS)}.{extra}")
    if not isinstance(invert, (bool, np.bool_)):
        raise TypeError(f"invert must be True or False, got {invert!r}.")
    allowed = _METHOD_PARAMS[method]
    unknown = [k for k in params if k not in allowed]
    if unknown:
        raise TypeError(
            f"method='{method}' does not take {unknown}. It accepts {list(allowed) or 'no extra parameters'}."
        )
    img = _check_gray(img, "threshold")

    if method == "adaptive":
        tmap = local_threshold_map(img, invert=invert, **params)
        f = img.astype(np.float32)
        fg = f <= tmap if invert else f > tmap
        return _to_mask(fg), None

    if method == "manual":
        if "value" not in params:
            raise TypeError("method='manual' needs value=..., e.g. threshold(img, 'manual', value=120).")
        t = params["value"]
        if isinstance(t, bool) or not isinstance(t, (int, float, np.integer, np.floating)):
            raise TypeError(f"value must be a number, got {t!r}.")
        t = int(t) if isinstance(t, (int, np.integer)) else float(t)
    else:
        t = otsu_threshold(img, **params) if method == "otsu" else triangle_threshold(img, **params)
        if img.min() == img.max():
            # a flat image has no particles to find, whatever the polarity
            return np.zeros(img.shape, np.uint8), t

    fg = img <= t if invert else img > t
    return _to_mask(fg), t


# ---------------------------------------------------------------------------
# helpers for the failure cases
# ---------------------------------------------------------------------------

def guess_invert(img: np.ndarray) -> bool:
    """Guess the polarity: ``True`` if particles look **darker** than the background.

    Rule of thumb: the background is the class that covers more of the image.
    Split with Otsu; if most pixels are on the bright side, the background is
    bright and the particles are dark. Fails when particles cover more than
    half the field of view, so check the result once per image series.
    """
    img = _check_gray(img, "guess_invert")
    t = otsu_threshold(img)
    return bool(np.count_nonzero(img > t) > img.size / 2)


def _check_mask(mask: object, fn: str) -> np.ndarray:
    _check_array(mask)
    assert isinstance(mask, np.ndarray)
    if mask.ndim != 2:
        raise ValueError(f"{fn}: expected a 2D mask, got shape {mask.shape}.")
    return mask


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill background regions that are completely enclosed by particle pixels.

    Fixes ring-shaped masks from transparent particles (bright or dark rim,
    centre the same grey as the background). Works by flood-filling the
    background from the image border: whatever background the flood cannot
    reach is a hole. A hole that touches the border is not filled.
    """
    mask = _check_mask(mask, "fill_holes")
    fg = (mask > 0).astype(np.uint8)
    h, w = fg.shape
    # pad with background so the flood can go all the way round the image
    padded = np.zeros((h + 2, w + 2), np.uint8)
    padded[1:-1, 1:-1] = fg
    flood = padded.copy()
    ff_mask = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 1)       # reachable background -> 1
    holes = flood[1:-1, 1:-1] == 0                  # never reached and not particle
    return _to_mask((fg > 0) | holes)


def clear_border(mask: np.ndarray, buffer: int = 0) -> np.ndarray:
    """Remove particles that touch the image edge (or lie within ``buffer`` px of it).

    A particle cut by the frame is measured too small, so for size
    distributions it is safer to drop it than to count a wrong size.
    Uses 8-connectivity (diagonal neighbours belong to the same particle).
    """
    mask = _check_mask(mask, "clear_border")
    if isinstance(buffer, bool) or not isinstance(buffer, (int, np.integer)) or buffer < 0:
        raise ValueError(f"buffer must be an int >= 0, got {buffer!r}.")
    fg = (mask > 0).astype(np.uint8)
    n, labels = cv2.connectedComponents(fg, connectivity=8)
    b = int(buffer) + 1
    edge = np.concatenate([labels[:b].ravel(), labels[-b:].ravel(), labels[:, :b].ravel(), labels[:, -b:].ravel()])
    touching = np.unique(edge[edge > 0])
    return _to_mask((fg > 0) & ~np.isin(labels, touching))


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection over union of two masks (1.0 = identical, 0.0 = no overlap).

    Used to score a segmentation against a ground-truth mask. Two empty masks
    count as identical (1.0).
    """
    a = _check_mask(a, "mask_iou") > 0
    b = _check_mask(b, "mask_iou") > 0
    if a.shape != b.shape:
        raise ValueError(f"mask_iou: shapes differ, {a.shape} vs {b.shape}.")
    union = np.count_nonzero(a | b)
    return 1.0 if union == 0 else np.count_nonzero(a & b) / union


# ---------------------------------------------------------------------------
# Stage 4: morphological clean-up
# ---------------------------------------------------------------------------
#
# Morphology looks only at the *shape* of the white regions of a mask, never
# at grey levels. Every operation slides a small binary stencil, the
# structuring element (kernel), over the mask:
#
#   erosion   a pixel stays white only if the WHOLE kernel fits inside white
#             (a minimum filter): particles shrink, specks smaller than the
#             kernel vanish, thin bridges break.
#   dilation  a pixel becomes white if the kernel touches ANY white pixel
#             (a maximum filter): particles grow, small holes and gaps close.
#   opening   erosion then dilation: removes what the kernel cannot fit in,
#             roughly keeps the size of everything else.
#   closing   dilation then erosion: fills what the kernel cannot fit in
#             (holes, gaps, notches), roughly keeps the size of the rest.

KERNEL_SHAPES = ("ellipse", "rect", "cross")
MORPH_OPS = ("erode", "dilate", "open", "close")

_CV_SHAPES = {"rect": cv2.MORPH_RECT, "cross": cv2.MORPH_CROSS}
_CV_OPS = {"erode": cv2.MORPH_ERODE, "dilate": cv2.MORPH_DILATE, "open": cv2.MORPH_OPEN, "close": cv2.MORPH_CLOSE}

# defaults of refine_mask(), in one place so the pipeline and the app reuse them
REFINE_DEFAULTS: dict[str, Any] = {
    "open_ksize": 3,
    "close_ksize": 3,
    "iterations": 1,
    "kernel_shape": "ellipse",
    "fill": True,
    "min_area_px": 20,
    "drop_border": True,
    "border_buffer": 0,
}


def _choice(value: object, options: tuple[str, ...], name: str) -> str:
    if value not in options:
        hint = difflib.get_close_matches(str(value), options, n=1)
        extra = f" Did you mean '{hint[0]}'?" if hint else ""
        raise ValueError(f"Unknown {name} '{value}'. Choose one of {list(options)}.{extra}")
    return str(value)


def _check_int(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an int, got {type(value).__name__} ({value!r}).")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}.")
    return int(value)


def make_kernel(ksize: int = 3, shape: str = "ellipse") -> np.ndarray:
    """Structuring element: a ``ksize`` x ``ksize`` ``uint8`` array of 0/1.

    * ``"ellipse"``: a digital disc of radius ``r = ksize // 2`` (pixels with
      ``x**2 + y**2 <= r**2``, the same as ``skimage.morphology.disk``). Treats
      every direction the same, so it changes round particles evenly; the
      default for particles. Built here rather than with OpenCV's
      ``MORPH_ELLIPSE`` because that one is not symmetric for some sizes (its
      5x5 is wider than it is tall), which would stretch particles sideways.
    * ``"rect"``: a full square. Fastest (OpenCV splits it into a row and a
      column pass) but it reaches further along diagonals (by sqrt 2), so round
      particles become slightly square.
    * ``"cross"``: a plus sign, one pixel thick; the gentlest.

    ``ksize`` must be odd so the kernel has a centre pixel. ``ksize=1`` is the
    identity (a single pixel), handy as an "off" value in parameter sweeps.
    """
    ksize = _check_int(ksize, "ksize", 1)
    if ksize % 2 == 0:
        raise ValueError(f"ksize must be odd so the kernel has a centre pixel, got {ksize}. Try {ksize + 1}.")
    shape = _choice(shape, KERNEL_SHAPES, "kernel_shape")
    if shape == "ellipse":
        r = ksize // 2
        y, x = np.mgrid[-r:r + 1, -r:r + 1]
        return (x * x + y * y <= r * r).astype(np.uint8)
    return cv2.getStructuringElement(_CV_SHAPES[shape], (ksize, ksize))


def morph(
    mask: np.ndarray,
    op: str,
    ksize: int = 3,
    iterations: int = 1,
    kernel_shape: str = "ellipse",
) -> np.ndarray:
    """One morphological operation (``"erode"``, ``"dilate"``, ``"open"``, ``"close"``).

    ``iterations`` repeats the erosion/dilation step(s): ``open`` with 2
    iterations is erode, erode, dilate, dilate, which behaves like a kernel
    about twice as large. Pixels outside the image are treated as "neutral"
    (OpenCV's default), so particles touching the frame are not eroded from
    the outside. Returns a new ``uint8`` 0/255 mask.
    """
    mask = _check_mask(mask, "morph")
    op = _choice(op, MORPH_OPS, "op")
    iterations = _check_int(iterations, "iterations", 1)
    kernel = make_kernel(ksize, kernel_shape)
    fg = _to_mask(mask > 0)
    return cv2.morphologyEx(fg, _CV_OPS[op], kernel, iterations=iterations)


def clean_mask(
    mask: np.ndarray,
    open_ksize: int = 3,
    close_ksize: int = 3,
    iterations: int = 1,
    kernel_shape: str = "ellipse",
) -> np.ndarray:
    """Opening (remove specks, cut thin bridges) followed by closing (fill pinholes, seal gaps).

    Set a size to 0 or 1 to skip that step. Opening comes first on purpose:
    closing first would glue noise specks onto nearby particles before
    opening had a chance to remove them.

    Size bias, in one line: opening deletes every particle narrower than
    ``open_ksize`` and rounds off corners (sizes slightly smaller); closing
    fills notches and merges particles closer than ``close_ksize`` (sizes
    larger, counts lower). Keep both kernels well below the smallest particle.
    """
    mask = _check_mask(mask, "clean_mask")
    out = _to_mask(mask > 0)
    for op, k in (("open", open_ksize), ("close", close_ksize)):
        k = _check_int(k, f"{op}_ksize", 0)
        if k > 1:
            out = morph(out, op, k, iterations, kernel_shape)
    return out


def remove_small_objects(mask: np.ndarray, min_area_px: int = 20, connectivity: int = 8) -> np.ndarray:
    """Delete connected blobs with fewer than ``min_area_px`` pixels.

    Unlike opening, this never changes the shape of the particles it keeps:
    a blob is either kept exactly or removed whole. Choose ``min_area_px``
    from the smallest particle you trust (see the pixelation rule of thumb
    in ``docs/stage4_concepts.md``); a disc of diameter d has about
    ``pi * d**2 / 4`` pixels (d = 5 px -> ~20 px).
    """
    mask = _check_mask(mask, "remove_small_objects")
    min_area_px = _check_int(min_area_px, "min_area_px", 0)
    if connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity!r}.")
    fg = (mask > 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=connectivity)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area_px
    keep[0] = False  # label 0 is the background
    return _to_mask(keep[labels])


def count_components(mask: np.ndarray, connectivity: int = 8) -> int:
    """Number of separate white blobs in a mask (a quick particle count).

    ``connectivity=8`` joins diagonal neighbours into one blob, 4 does not.
    """
    mask = _check_mask(mask, "count_components")
    if connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity!r}.")
    n, _ = cv2.connectedComponents((mask > 0).astype(np.uint8), connectivity=connectivity)
    return int(n - 1)


def refine_mask(
    mask: np.ndarray,
    open_ksize: int = REFINE_DEFAULTS["open_ksize"],
    close_ksize: int = REFINE_DEFAULTS["close_ksize"],
    iterations: int = REFINE_DEFAULTS["iterations"],
    kernel_shape: str = REFINE_DEFAULTS["kernel_shape"],
    fill: bool = REFINE_DEFAULTS["fill"],
    min_area_px: int = REFINE_DEFAULTS["min_area_px"],
    drop_border: bool = REFINE_DEFAULTS["drop_border"],
    border_buffer: int = REFINE_DEFAULTS["border_buffer"],
) -> np.ndarray:
    """The whole Stage 4 clean-up in a fixed, sensible order.

    1. :func:`clean_mask`: opening then closing;
    2. :func:`fill_holes` (if ``fill``): closing sealed the rims, now fill them;
    3. :func:`remove_small_objects`: drop what is left below ``min_area_px``;
    4. :func:`clear_border` (if ``drop_border``): drop particles cut by the frame.

    The size filter runs after the morphology because opening can break a
    blob into pieces that are then too small, and before the border step
    so that edge debris does not matter either way.
    """
    out = clean_mask(mask, open_ksize, close_ksize, iterations, kernel_shape)
    if fill:
        out = fill_holes(out)
    if min_area_px > 0:
        out = remove_small_objects(out, min_area_px)
    if drop_border:
        out = clear_border(out, border_buffer)
    return out
