import io

import cv2
import numpy as np
import pytest
import tifffile
from PIL import ExifTags, Image, ImageOps

from particle_analyzer.analysis import analyze
from particle_analyzer.backends import CLASSICAL_PRESETS, ClassicalBackend
from particle_analyzer.images import read_photo
from particle_analyzer.synthetic import SyntheticSettings, make_image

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


@pytest.mark.parametrize(
    "change",
    [
        lambda photo: photo.astype(np.float32),
        lambda photo: photo.astype(np.float32) / 255,  # from 0 to 1
        lambda photo: photo.astype(np.float32) - 200,  # mostly below zero
        lambda photo: photo.astype(np.float64) * 1e-6,
        lambda photo: photo.astype(np.int16) - 100,
        lambda photo: photo.astype(np.int32) * 1000,
    ],
    ids=["float", "0 to 1", "negative", "tiny", "int16", "int32"],
)
def test_tiff_files_with_unusual_numbers(change):
    """ImageJ saves these after a calculation. They must look like the same photo with 16 bits."""
    photo = make_image(SyntheticSettings(particle_count=30), seed=1).image
    expected = read_photo(encode(photo.astype(np.uint16), ".tiff")).astype(int)
    result = read_photo(encode(change(photo), ".tiff"))
    assert np.abs(result - expected).max() <= 1  # only a difference in rounding
    before, after = (len(analyze(ClassicalBackend().segment(p)).particles) for p in (photo, result))
    assert before == after > 0


def test_pixels_that_are_not_a_number_count_as_dark():
    photo = np.full((40, 40), 5.0, dtype=np.float32)
    photo[:, 20:] = 9.0
    photo[10:20, 10:20] = np.nan
    result = read_photo(encode(photo, ".tiff"))
    assert result[15, 15] == result[0, 0] == 0
    assert result[0, 39] == 255


def test_a_photo_without_any_number_is_refused():
    with pytest.raises(ValueError, match="no readable pixels"):
        read_photo(encode(np.full((8, 8), np.nan, dtype=np.float32), ".tiff"))


def test_a_32_bit_photo_of_one_value_has_no_particles():
    photo = read_photo(encode(np.full((60, 60), 0.5, dtype=np.float32), ".tiff"))
    assert np.unique(photo).size == 1


def encode_tiff(image, **how):
    file = io.BytesIO()
    tifffile.imwrite(file, image, photometric="rgb", **how)
    return file.getvalue()


@pytest.mark.parametrize("kind", [np.uint8, np.uint16, np.float32])
@pytest.mark.parametrize("compression", [None, "zlib"])
@pytest.mark.parametrize("byteorder", ["<", ">"])
def test_a_tiff_with_all_red_first_then_green_then_blue(kind, compression, byteorder):
    """OpenCV reads such a file wrongly if the colours have more than 8 bits."""
    colours = [GRADIENT, GRADIENT[:, ::-1], GRADIENT // 2]  # different, to notice a wrong order
    pixel_by_pixel = np.stack(colours, axis=-1).astype(kind)
    plane_by_plane = np.stack(colours).astype(kind)
    how = {"compression": compression, "byteorder": byteorder}

    result = read_photo(encode_tiff(plane_by_plane, planarconfig="separate", **how))
    expected = read_photo(encode_tiff(pixel_by_pixel, planarconfig="contig", **how))
    assert np.array_equal(result, expected)


def test_colour_planes_with_transparency_and_16_bits():
    photo = np.stack([GRADIENT] * 4).astype(np.uint16)
    data = encode_tiff(photo, planarconfig="separate", extrasamples=["unassalpha"])
    assert np.array_equal(read_photo(data), read_photo(encode(photo[0], ".tiff")))


def test_damaged_colour_planes_get_a_readable_message():
    planes = np.stack([GRADIENT] * 3).astype(np.uint16)
    data = encode_tiff(planes, planarconfig="separate", compression="zlib")
    middle = len(data) // 2
    broken = data[: middle - 20] + bytes(40) + data[middle + 20 :]
    with pytest.raises(ValueError, match="can't be read as a photo"):
        read_photo(broken)


def test_the_size_limit_also_holds_for_tiff_files_that_pillow_cannot_read():
    """A file of a few hundred kB would unpack into gigabytes."""
    black = np.zeros((7000, 7000, 3), dtype=np.float32)
    data = encode_tiff(black, compression="zlib")
    assert len(data) < 1_000_000
    with pytest.raises(ValueError, match="limit is 40 megapixels"):
        read_photo(data)


@pytest.mark.parametrize(
    "stored",
    [
        GRADIENT > 100,
        GRADIENT,
        GRADIENT.astype(np.uint16) * 300,
        GRADIENT.astype(np.int16) * 300 - 30_000,
        GRADIENT.astype(np.int32) * 1000,
        GRADIENT.astype(np.float32) / 255,
    ],
    ids=["1 bit", "8 bits", "16 bits", "int16", "int32", "float"],
)
def test_a_tiff_in_which_0_means_white(stored):
    """The same numbers with the opposite meaning must give exactly the negative."""
    files = {}
    for lowest_is in ("minisblack", "miniswhite"):
        file = io.BytesIO()
        tifffile.imwrite(file, stored, photometric=lowest_is)
        files[lowest_is] = read_photo(file.getvalue())
    assert files["minisblack"][0, 0] < files["minisblack"][0, -1]
    assert np.array_equal(files["miniswhite"], 255 - files["minisblack"])


def test_dark_particles_stay_dark_in_a_16_bit_tiff_in_which_0_means_white():
    photo = make_image(SyntheticSettings(particle_count=30), seed=1).image
    file = io.BytesIO()
    tifffile.imwrite(file, 65535 - photo.astype(np.uint16) * 257, photometric="miniswhite")
    backend = CLASSICAL_PRESETS["Dark particles, bright background"]
    before, after = (
        len(analyze(backend.segment(p)).particles) for p in (photo, read_photo(file.getvalue()))
    )
    assert before == after > 0
