"""Open a photo from the raw bytes of a file, as an upload gives them."""

import io

import cv2
import numpy as np
from PIL import Image

from particle_analyzer.preprocessing import to_grayscale

# A small file can unpack into a gigantic picture, for example a PNG of one colour, and that would
# use up the memory of the server. 40 megapixels is more than nearly all cameras take.
MAX_PIXELS = 40_000_000

# Keep 16-bit photos at 16 bits (to_grayscale then stretches them properly), and keep the colours.
# Unlike IMREAD_UNCHANGED, these two also turn a phone photo the right way up: phones often save it
# sideways, with a note in the file (EXIF) on how to turn it.
HOW_TO_READ = cv2.IMREAD_ANYDEPTH | cv2.IMREAD_ANYCOLOR


def read_photo(data: bytes) -> np.ndarray:
    """The photo in grey, 0 to 255. Raises ValueError with a readable message if that fails."""
    if _pixel_count(data) > MAX_PIXELS:
        limit = MAX_PIXELS // 1_000_000
        raise ValueError(f"This photo is too large. The limit is {limit} megapixels")
    try:
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), HOW_TO_READ)
    except cv2.error:  # an empty file, or an impossibly large picture
        image = None
    if image is None:
        raise ValueError("This file can't be read as a photo. Try PNG, JPEG, TIFF or BMP")
    if image.dtype not in (np.uint8, np.uint16):
        image = _stretch_to_16_bits(image)
    return to_grayscale(image)


def _stretch_to_16_bits(image: np.ndarray) -> np.ndarray:
    """For 32-bit TIFF files, which ImageJ saves after a calculation such as "subtract background".

    Their numbers can be anything: 0 to 1, below zero, or "not a number" where the program had no
    answer. So the darkest value becomes 0 and the brightest 65535. In between, 65536 steps are far
    finer than a camera, so nothing that matters is lost.
    """
    values = image.astype(np.float32)  # float64 would need twice the memory
    known = np.isfinite(values)
    if not known.any():
        raise ValueError("This photo has no readable pixels")
    darkest, brightest = float(values[known].min()), float(values[known].max())
    values[~known] = darkest
    range_used = (brightest - darkest) or 1.0  # a photo of one single value stays one value
    values -= darkest  # in place, because every copy of a large photo costs 160 MB
    values *= 65535 / range_used
    return np.round(values, out=values).astype(np.uint16)


def _pixel_count(data: bytes) -> int:
    """Width times height, as written at the start of the file. Nothing is unpacked for this."""
    try:
        with Image.open(io.BytesIO(data)) as picture:
            return picture.width * picture.height
    except Image.DecompressionBombError:  # Pillow has a limit of its own, and it is higher
        return MAX_PIXELS + 1
    except (OSError, ValueError, SyntaxError):
        return 0  # not a format that Pillow knows. OpenCV has the last word
