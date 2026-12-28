import io

import cv2
import numpy as np
import pytest
from PIL import ExifTags, Image, ImageOps

from particle_analyzer.images import read_photo

GRADIENT = np.tile(np.arange(0, 200, 2, dtype=np.uint8), (50, 1))


def encode(image, extension=".png"):
    return cv2.imencode(extension, image)[1].tobytes()


@pytest.mark.parametrize("extension", [".png", ".tiff", ".bmp"])
def test_grey_photo_comes_back_unchanged(extension):
    assert np.array_equal(read_photo(encode(GRADIENT, extension)), GRADIENT)


def test_colour_photo_becomes_grey():
    assert read_photo(encode(cv2.merge([GRADIENT] * 3))).shape == GRADIENT.shape


def test_a_dim_16_bit_photo_uses_the_full_range():
    photo = read_photo(encode(GRADIENT.astype(np.uint16) * 10))
    assert photo.dtype == np.uint8
    assert (photo.min(), photo.max()) == (0, 255)


@pytest.mark.parametrize("note", range(1, 9))  # the eight ways to turn and mirror a photo
@pytest.mark.parametrize("kind", ["JPEG", "PNG", "TIFF"])
def test_a_photo_saved_sideways_is_turned_the_right_way_up(kind, note):
    photo = Image.fromarray(GRADIENT)
    exif = photo.getexif()
    exif[ExifTags.Base.Orientation] = note
    file = io.BytesIO()
    photo.save(file, kind, exif=exif)
    expected = np.array(ImageOps.exif_transpose(Image.open(file)), dtype=int)

    turned = read_photo(file.getvalue())
    assert turned.shape == expected.shape
    assert np.abs(turned - expected).max() < 10  # JPEG changes the brightness a little


@pytest.mark.parametrize("data", [b"", b"this is a text file", encode(GRADIENT)[:20]])
def test_other_files_get_a_readable_message(data):
    with pytest.raises(ValueError, match="can't be read as a photo"):
        read_photo(data)


@pytest.mark.parametrize("side", [7000, 20_000])  # above our limit, and above Pillow's own as well
def test_a_small_file_with_a_gigantic_picture_is_refused(side):
    file = io.BytesIO()
    Image.new("1", (side, side)).save(file, "PNG")
    assert len(file.getvalue()) < 1_000_000
    with pytest.raises(ValueError, match="limit is 40 megapixels"):
        read_photo(file.getvalue())
