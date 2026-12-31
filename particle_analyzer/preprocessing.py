"""Turn a microscope image into a clean black-and-white mask: 255 is particle, 0 is background.

The steps, in order (make_mask runs them all):

    to_grayscale     one brightness number per pixel, 0 to 255
    denoise          remove camera noise without moving the edges
    has_dark_particles   decide whether particles are darker or brighter than the background
    find_view        leave out a black frame, or the black around the round view of an eyepiece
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

# A black surround: a frame, or what lies around the round view of an eyepiece.
SURROUND_BRIGHTNESS = 0.25  # at most this bright, compared with the brightest parts of the photo
SMALLEST_SURROUND = 0.02  # part of the photo. Less than this hardly matters
SIMPLE_SHAPE = 0.85  # the view must fill this much of a rubber band stretched around it
JUMP_WIDTH = 8  # pixels beside it, in which the brightness must have at least doubled

# A hole larger than this part of the photo is no bright spot in a crystal, but the view itself,
# inside such a surround.
LARGEST_HOLE = 0.25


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
        view = find_view(gray)
        if settings.flatten:
            gray = flatten_light(gray, view)
        mask = otsu_threshold(gray, settings.min_contrast, view)
        # The surround counts as white, so that a particle it cuts off is cut off by the edge.
        mask[~view] = 255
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


def find_view(gray: np.ndarray) -> np.ndarray:
    """True for the pixels that show the sample, False for a black surround. Usually all True.

    Black pixels belong to a surround if they are connected with a corner of the photo. If they
    took part in the next two steps, they would pull the cut-off down and make particles too small.

    Two other things can be black in a corner:
    - The background between bright grains. But then what is left are the grains, a ragged shape,
      while a real view is a full disc or rectangle.
    - A corner that gets little light. But there the brightness fades, while a surround ends with a
      jump.
    """
    limit = SURROUND_BRIGHTNESS * np.percentile(gray, 95)
    _count, areas = cv2.connectedComponents((gray <= limit).astype(np.uint8))
    corners = areas[[0, 0, -1, -1], [0, -1, 0, -1]]
    surround = np.isin(areas, corners[corners > 0])  # number 0 is everything that isn't black
    view = ~surround
    everything = np.ones(gray.shape, dtype=bool)
    if not SMALLEST_SURROUND <= surround.mean() < 1:  # 1: the whole photo is black
        return everything

    rubber_band = cv2.convexHull(cv2.findNonZero(view.astype(np.uint8)))
    is_simple = np.count_nonzero(view) >= SIMPLE_SHAPE * cv2.contourArea(rubber_band)
    square = np.ones((2 * JUMP_WIDTH + 1, 2 * JUMP_WIDTH + 1), dtype=np.uint8)
    beside = view & (cv2.dilate(surround.astype(np.uint8), square) > 0)
    is_jump = np.median(gray[beside]) >= 2 * limit
    return view if is_simple and is_jump else everything


def flatten_light(gray: np.ndarray, view: np.ndarray) -> np.ndarray:
    """Make the background equally bright everywhere. Particles must be darker than background.

    Light multiplies: where the lamp gives half the light, background and particles both come out
    half as bright. So dividing by the lighting undoes it for both.
    """
    height, width = gray.shape
    shrink = min(1, LIGHT_MAP_SIZE / min(height, width))
    small = cv2.resize(gray, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
    small_view = cv2.resize(view.astype(np.uint8), small.shape[::-1], interpolation=cv2.INTER_AREA)
    light = _estimate_light(small, small_view > 0)
    light = cv2.resize(light, (width, height), interpolation=cv2.INTER_LINEAR)
    flat = gray / light * light[view].mean()  # the average keeps it about as bright as it was
    return np.clip(np.round(flat), 0, 255).astype(np.uint8)


def _estimate_light(gray: np.ndarray, view: np.ndarray) -> np.ndarray:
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

    in_view = view.ravel()
    is_background = in_view  # first guess: all of it
    for _ in range(MAX_LIGHT_ROUNDS):
        # Least squares: the weight for each term that brings the surface closest to the pixels.
        weights, *_ = np.linalg.lstsq(
            surface_terms[is_background], brightness[is_background], rcond=None
        )
        light = np.maximum(surface_terms @ weights, 1)  # never zero, because we divide by it

        flat = np.clip(brightness / light * 100, 0, 255).astype(np.uint8)
        improved = in_view & (flat > _otsu_cutoff(flat[in_view]))
        if np.array_equal(improved, is_background):
            break
        is_background = improved
    return light.reshape(height, width).astype(np.float32)


def _otsu_cutoff(pixels: np.ndarray) -> float:
    """Otsu tries every cut-off from 0 to 255 and keeps the one that makes the two groups, darker
    and brighter, as uniform as possible inside.
    """
    cutoff, _ = cv2.threshold(pixels, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return cutoff


def otsu_threshold(gray: np.ndarray, min_contrast: float, view: np.ndarray) -> np.ndarray:
    """One cut-off for the whole view, chosen by Otsu's method. Dark pixels become 255."""
    is_dark = gray <= _otsu_cutoff(gray[view])
    # Otsu always finds two groups, even in an empty image, where it splits the noise in half.
    # If the groups are hardly different, the honest answer is "no particles".
    dark, bright = gray[view & is_dark], gray[view & ~is_dark]
    if dark.size == 0 or bright.size == 0 or bright.mean() - dark.mean() < min_contrast:
        return np.zeros_like(gray)
    return np.where(is_dark, 255, 0).astype(np.uint8)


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

    # Number the connected black areas. One that doesn't reach the edge of the photo has particle
    # all around it, so it is a hole. `boxes` has a row per area: left, top, width, height, pixels.
    _count, areas, boxes, _ = cv2.connectedComponentsWithStats(255 - opened, connectivity=4)
    left, top, width, height, pixels = boxes.T
    inside_rows = (top > 0) & (top + height < mask.shape[0])
    inside_columns = (left > 0) & (left + width < mask.shape[1])
    is_hole = inside_rows & inside_columns & (pixels <= LARGEST_HOLE * mask.size)
    is_hole[0] = False  # number 0 is not an area: it stands for all the white pixels
    opened[is_hole[areas]] = 255
    return opened


def _odd(size: float) -> int:
    """OpenCV wants windows of odd size (so that there is a middle pixel), at least 3."""
    return max(3, int(size) | 1)
