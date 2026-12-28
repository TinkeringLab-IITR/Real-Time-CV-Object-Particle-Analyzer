"""Turn a microscope image into a clean black-and-white mask: 255 is particle, 0 is background.

The steps, in order (make_mask runs them all):

    to_grayscale     one brightness number per pixel, 0 to 255
    denoise          remove camera noise without moving the edges
    has_dark_particles   decide whether particles are darker or brighter than the background
    flatten_light    make the background equally bright everywhere
    otsu_threshold   choose the cut-off between "particle" and "background"
    clean_mask       remove specks, fill holes
"""

import enum
from dataclasses import dataclass

import cv2
import numpy as np

# The lighting is worked out on a copy that is at most this many pixels on its shorter side. Light
# changes so slowly across the image that a small copy is enough, and much faster.
LIGHT_MAP_SIZE = 256
LIGHT_DEGREE = 3  # the lighting is a smooth surface made of 1, x, y, x*y ... up to x^3 and y^3
MAX_LIGHT_ROUNDS = 10


class ThresholdMethod(enum.StrEnum):
    OTSU = "otsu"
    ADAPTIVE = "adaptive"


@dataclass(frozen=True)
class PreprocessSettings:
    method: ThresholdMethod = ThresholdMethod.OTSU
    dark_particles: bool | None = None  # None means: find out from the image

    denoise_size: int = 5  # median filter size in pixels. Odd, and smaller than any particle
    opening_size: int = 3  # specks smaller than this many pixels are removed

    # Right for clear crystals, which often have a bright spot in the middle. Turn it off for solid
    # particles in a crowded image, where a hole is a gap between particles that touch.
    fill_holes: bool = True

    # Size of "the neighbourhood" of a pixel, as a fraction of the image's shorter side.
    window_fraction: float = 0.25

    # Only for OTSU.
    flatten: bool = True
    min_contrast: float = 10.0  # grey levels. With less than this there is nothing to see

    # Only for ADAPTIVE: how much darker than its neighbourhood a pixel must be, in grey levels.
    adaptive_offset: float = 10.0


def make_mask(image: np.ndarray, settings: PreprocessSettings | None = None) -> np.ndarray:
    """Run every step on one image, as loaded by cv2.imread (grey, BGR or BGRA)."""
    settings = settings or PreprocessSettings()
    gray = denoise(to_grayscale(image), settings.denoise_size)
    window = _odd(min(gray.shape) * settings.window_fraction)

    dark = settings.dark_particles
    if dark is None:
        dark = has_dark_particles(gray, window)
    if not dark:
        gray = 255 - gray  # a negative. From here on, particles are always the dark part

    if settings.method == ThresholdMethod.ADAPTIVE:
        mask = adaptive_threshold(gray, window, settings.adaptive_offset)
    else:
        if settings.flatten:
            gray = flatten_light(gray)
        mask = otsu_threshold(gray, settings.min_contrast)
    return clean_mask(mask, settings.opening_size, settings.fill_holes)


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Accepts 8-bit and 16-bit images, with 1, 3 (BGR) or 4 (BGRA) channels."""
    if image.size == 0 or image.dtype not in (np.uint8, np.uint16):
        raise ValueError("Expected a non-empty image with 8 or 16 bits per channel")
    if image.ndim == 3 and image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    elif image.ndim != 2:
        raise ValueError(f"Expected a grey or colour image, got an array of shape {image.shape}")

    if image.dtype == np.uint16:
        # Many scientific cameras store 12 bits inside 16, so dividing by 256 would give an almost
        # black image. Stretch the range that is really used instead. A camera can have a few stuck
        # pixels that always give the highest value. The median removes them, so that they don't
        # count as part of that range.
        calm = cv2.medianBlur(image, 3)
        image = np.clip(image, calm.min(), calm.max())
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    return image


def denoise(gray: np.ndarray, size: int) -> np.ndarray:
    """Replace each pixel by the median of the `size` x `size` pixels around it.

    An average would smear the edges, and the edges are what we are going to measure. A median
    keeps them sharp and ignores single wild pixels.
    """
    return cv2.medianBlur(gray, size)


def has_dark_particles(gray: np.ndarray, window: int) -> bool:
    """Are the particles darker than the background? True if background fills most of the image.

    With dark particles, the average around a pixel is pulled down, so most pixels (which are
    background) are brighter than their own neighbourhood. Comparing with the neighbourhood, and
    not with the whole image, keeps this right under uneven light.
    """
    gray = gray.astype(np.float32)
    return bool(np.median(gray - cv2.blur(gray, (window, window))) > 0)


def flatten_light(gray: np.ndarray) -> np.ndarray:
    """Make the background equally bright everywhere. Particles must be darker than background.

    Light multiplies: where the lamp gives half the light, background and particles both come out
    half as bright. So dividing by the lighting undoes it for both.
    """
    height, width = gray.shape
    shrink = min(1, LIGHT_MAP_SIZE / min(height, width))
    small = cv2.resize(gray, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
    light = cv2.resize(_estimate_light(small), (width, height), interpolation=cv2.INTER_LINEAR)
    flat = gray / light * light.mean()  # the average keeps the image about as bright as it was
    return np.clip(np.round(flat), 0, 255).astype(np.uint8)


def _estimate_light(gray: np.ndarray) -> np.ndarray:
    """How bright the background is at every pixel, also where a particle covers it.

    Fitting a smooth surface needs to know which pixels are background, and finding the background
    needs even light. So guess one, improve the other, and repeat until nothing changes.
    """
    height, width = gray.shape
    y, x = np.meshgrid(np.linspace(-1, 1, height), np.linspace(-1, 1, width), indexing="ij")
    terms = [
        (x**i * y**j).ravel() for i in range(LIGHT_DEGREE + 1) for j in range(LIGHT_DEGREE + 1 - i)
    ]
    surface_terms = np.stack(terms, axis=1)  # one row per pixel, one column per term
    brightness = gray.ravel().astype(float)

    is_background = np.ones(brightness.size, dtype=bool)  # first guess: all of it
    for _ in range(MAX_LIGHT_ROUNDS):
        # Least squares: the weight for each term that brings the surface closest to the pixels.
        weights, *_ = np.linalg.lstsq(
            surface_terms[is_background], brightness[is_background], rcond=None
        )
        light = np.maximum(surface_terms @ weights, 1)  # never zero, because we divide by it

        flat = np.clip(brightness / light * 100, 0, 255).astype(np.uint8)
        cutoff, _ = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        improved = flat > cutoff
        if np.array_equal(improved, is_background):
            break
        is_background = improved
    return light.reshape(height, width).astype(np.float32)


def otsu_threshold(gray: np.ndarray, min_contrast: float) -> np.ndarray:
    """One cut-off for the whole image, chosen by Otsu's method. Dark pixels become 255.

    Otsu tries every cut-off from 0 to 255 and keeps the one that makes the two groups, darker and
    brighter, as uniform as possible inside.
    """
    _cutoff, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)

    # Otsu always finds two groups, even in an empty image, where it splits the noise in half.
    # If the groups are hardly different, the honest answer is "no particles".
    dark, bright = gray[mask == 255], gray[mask == 0]
    if dark.size == 0 or bright.size == 0 or bright.mean() - dark.mean() < min_contrast:
        return np.zeros_like(gray)
    return mask


def adaptive_threshold(gray: np.ndarray, window: int, offset: float) -> np.ndarray:
    """A separate cut-off for every pixel: the average of its neighbourhood, minus `offset`."""
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, window, offset
    )


def clean_mask(mask: np.ndarray, opening_size: int, fill_holes: bool = True) -> np.ndarray:
    """Remove specks that are too small to be particles, and fill holes inside the real ones."""
    # Opening = shrink, then grow back. What disappears while shrinking does not come back.
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (opening_size, opening_size))
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, brush)
    if not fill_holes:
        return opened

    # Keep only the outer outlines, and paint them in again as solid shapes.
    outlines, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return cv2.drawContours(np.zeros_like(mask), outlines, -1, 255, thickness=cv2.FILLED)


def _odd(size: float) -> int:
    """OpenCV wants windows of odd size (so that there is a middle pixel), at least 3."""
    return max(3, int(size) | 1)
