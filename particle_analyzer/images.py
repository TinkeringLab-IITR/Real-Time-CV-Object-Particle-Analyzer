"""Open a photo from the raw bytes of a file, as an upload gives them."""

import io

import cv2
import numpy as np
import tifffile
from PIL import Image

from particle_analyzer.preprocessing import to_grayscale

# A small file can unpack into a gigantic picture, for example a PNG of one colour, and that would
# use up the memory of the server. 40 megapixels is more than nearly all cameras take.
MAX_PIXELS = 40_000_000

# Keep 16-bit photos at 16 bits (to_grayscale then stretches them properly), and keep the colours.
# Unlike IMREAD_UNCHANGED, these two also turn a phone photo the right way up: phones often save it
# sideways, with a note in the file (EXIF) on how to turn it.
HOW_TO_READ = cv2.IMREAD_ANYDEPTH | cv2.IMREAD_ANYCOLOR

UNREADABLE = "This file can't be read as a photo. Try PNG, JPEG, TIFF or BMP"


def read_photo(data: bytes) -> np.ndarray:
    """The photo in grey, 0 to 255. Raises ValueError with a readable message if that fails."""
    page = _first_tiff_page(data)
    if _pixel_count(data, page) > MAX_PIXELS:
        limit = MAX_PIXELS // 1_000_000
        raise ValueError(f"This photo is too large. The limit is {limit} megapixels")
    if page is not None and _has_colour_planes(page):
        image = _join_colour_planes(page)
    else:
        try:
            image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), HOW_TO_READ)
        except cv2.error:  # an empty file, or an impossibly large picture
            image = None
    if image is None:
        raise ValueError(UNREADABLE)
    if image.dtype not in (np.uint8, np.uint16):
        image = _stretch_to_16_bits(image)
    gray = to_grayscale(image)
    return 255 - gray if page is not None and _is_stored_as_negative(page) else gray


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


def _pixel_count(data: bytes, page: tifffile.TiffPage | None) -> int:
    """Width times height, as written at the start of the file. Nothing is unpacked for this."""
    if page is not None:  # Pillow doesn't know every kind of TIFF, for example 32-bit colour
        return page.imagewidth * page.imagelength
    try:
        with Image.open(io.BytesIO(data)) as picture:
            return picture.width * picture.height
    except Image.DecompressionBombError:  # Pillow has a limit of its own, and it is higher
        return MAX_PIXELS + 1
    except (OSError, ValueError, SyntaxError):
        return 0  # not a format that Pillow knows. OpenCV has the last word


def _first_tiff_page(data: bytes) -> tifffile.TiffPage | None:
    """What a TIFF file says about its first picture. None for every other kind of file."""
    if not data.startswith((b"II", b"MM")):  # how every TIFF starts
        return None
    try:
        return tifffile.TiffFile(io.BytesIO(data)).pages.first
    except Exception:  # a damaged file can fail in many ways. OpenCV has the last word
        return None


def _has_colour_planes(page: tifffile.TiffPage) -> bool:
    """Is this a colour photo that OpenCV would get wrong, without saying so?

    Most files store red, green and blue of the first pixel, then of the second one, and so on. A
    TIFF may also store all the red first, then all the green, then all the blue. With more than 8
    bits per colour, OpenCV 5.1 then returns numbers that are not even in the file.
    """
    return (
        page.planarconfig == tifffile.PLANARCONFIG.SEPARATE
        and page.samplesperpixel >= 3
        and page.bitspersample != 8
    )


def _is_stored_as_negative(page: tifffile.TiffPage) -> bool:
    """Does 0 mean white in this file, and would OpenCV not say so?

    A TIFF says whether its lowest number is black or white. ImageJ writes "white" for a photo with
    an inverted colour table. OpenCV turns such a photo round by itself, but only up to 8 bits. With
    more, dark particles would come out bright.
    """
    return page.photometric == tifffile.PHOTOMETRIC.MINISWHITE and page.bitspersample > 8


def _join_colour_planes(page: tifffile.TiffPage) -> np.ndarray | None:
    """Read such a photo with tifffile. None if it is damaged or packed in an unknown way."""
    try:
        red, green, blue = page.asarray()[:3]  # there can be a fourth one, for transparency
    except Exception:
        return None
    image = np.dstack([blue, green, red])  # the order that OpenCV uses
    return image.astype(image.dtype.newbyteorder("="))  # some files store each number backwards
