"""Open a photo from the raw bytes of a file, as an upload gives them."""

import cv2
import numpy as np

from particle_analyzer.preprocessing import to_grayscale


def read_photo(data: bytes) -> np.ndarray:
    """The photo in grey, 0 to 255. Raises ValueError with a readable message if that fails."""
    try:
        # UNCHANGED keeps 16-bit photos at 16 bits. to_grayscale then stretches them properly.
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    except cv2.error:  # an empty file, or an impossibly large picture
        image = None
    if image is None:
        raise ValueError("This file can't be read as a photo. Try PNG, JPEG, TIFF or BMP")
    return to_grayscale(image)
