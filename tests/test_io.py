import cv2
import numpy as np
import pytest
import tifffile

from psa.io import image_info, load_image, to_display_uint8, to_rgb


@pytest.fixture
def color_png(tmp_path):
    img = np.zeros((10, 20, 3), dtype=np.uint8)
    img[:, :, 0] = 255  # pure blue in BGR
    path = tmp_path / "blue.png"
    cv2.imwrite(str(path), img)
    return path


def test_color_loads_as_bgr(color_png):
    img = load_image(color_png)
    assert img.shape == (10, 20, 3) and img.dtype == np.uint8
    assert tuple(img[0, 0]) == (255, 0, 0)          # B, G, R
    assert tuple(to_rgb(img)[0, 0]) == (0, 0, 255)  # R, G, B


def test_as_gray(color_png):
    g = load_image(color_png, as_gray=True)
    assert g.shape == (10, 20)


def test_gray_png_stays_2d(tmp_path):
    p = tmp_path / "g.png"
    cv2.imwrite(str(p), np.full((5, 6), 7, np.uint8))
    img = load_image(p)
    assert img.shape == (5, 6) and img.max() == 7


def test_16bit_tiff_keeps_depth(tmp_path):
    p = tmp_path / "deep.tif"
    data = np.array([[0, 1000], [40000, 65535]], dtype=np.uint16)
    tifffile.imwrite(p, data)
    img = load_image(p)
    assert img.dtype == np.uint16
    np.testing.assert_array_equal(img, data)


def test_rgba_drops_alpha(tmp_path):
    p = tmp_path / "a.png"
    cv2.imwrite(str(p), np.zeros((4, 4, 4), np.uint8))
    assert load_image(p).shape == (4, 4, 3)


def test_missing_file():
    with pytest.raises(FileNotFoundError, match="not found"):
        load_image("does/not/exist.png")


def test_directory(tmp_path):
    with pytest.raises(IsADirectoryError):
        load_image(tmp_path)


def test_empty_file(tmp_path):
    p = tmp_path / "empty.png"
    p.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        load_image(p)


def test_not_an_image(tmp_path):
    p = tmp_path / "notes.png"
    p.write_text("definitely not a png")
    with pytest.raises(ValueError, match="decode"):
        load_image(p)


def test_image_info():
    info = image_info(np.array([[3, 9], [1, 200]], dtype=np.uint8))
    assert info["shape"] == (2, 2)
    assert info["dtype"] == "uint8"
    assert (info["min"], info["max"]) == (1, 200)
    assert info["channels"] == 1 and info["bit_depth"] == 8


def test_image_info_rejects_path():
    with pytest.raises(TypeError):
        image_info("img.png")


def test_display_uint8_stretches_16bit():
    img = np.linspace(1000, 3000, 100, dtype=np.uint16).reshape(10, 10)
    out = to_display_uint8(img, 0, 100)
    assert out.dtype == np.uint8 and out.min() == 0 and out.max() == 255
