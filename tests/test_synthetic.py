import numpy as np

from psa.synthetic import make_circles_image


def test_reproducible_and_inside_frame():
    a, pa = make_circles_image(seed=1)
    b, pb = make_circles_image(seed=1)
    np.testing.assert_array_equal(a, b)
    assert len(pa) == len(pb) > 0
    for p in pa:
        r = p.diameter_px / 2
        assert r <= p.x <= 512 - r and r <= p.y <= 512 - r


def test_area_matches_diameter():
    _, parts = make_circles_image(seed=2, noise_std=0, blur_sigma=0)
    for p in parts:
        expected = np.pi * (p.diameter_px / 2) ** 2
        assert abs(p.area_px - expected) / expected < 0.15


def test_16bit():
    img, _ = make_circles_image(bit_depth=16)
    assert img.dtype == np.uint16 and img.max() > 255
