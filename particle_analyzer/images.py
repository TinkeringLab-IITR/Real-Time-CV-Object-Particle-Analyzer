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
    return to_grayscale(image)


def _pixel_count(data: bytes) -> int:
    """Width times height, as written at the start of the file. Nothing is unpacked for this."""
    try:
        with Image.open(io.BytesIO(data)) as picture:
            return picture.width * picture.height
    except Image.DecompressionBombError:  # Pillow has a limit of its own, and it is higher
        return MAX_PIXELS + 1
    except (OSError, ValueError, SyntaxError):
        return 0  # not a format that Pillow knows. OpenCV has the last word
