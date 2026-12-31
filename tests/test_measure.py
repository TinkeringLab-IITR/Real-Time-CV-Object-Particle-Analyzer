"""Stage 5 tests: labelling, find_particles, contour vs pixel area, basic_measurements, draw_overlay."""

import cv2
import numpy as np
import pandas as pd
import pytest

from psa.measure import (
    BASIC_COLUMNS,
    basic_measurements,
    contour_area_shoelace,
    find_particles,
    label_mask,
)
from psa.synthetic import make_circles_image
from psa.visualize import draw_overlay, particle_colors, to_rgb_uint8


def truth_mask(**kw):
    img, parts = make_circles_image(noise_std=0, blur_sigma=0, **kw)
    return np.where(img > 127, 255, 0).astype(np.uint8), parts


@pytest.fixture(scope="module")
def truth():
    return truth_mask(seed=0)


def rect_mask(shape=(20, 30), boxes=((2, 3, 5, 4),)):
    """boxes are (x, y, w, h)."""
    m = np.zeros(shape, np.uint8)
    for x, y, w, h in boxes:
        m[y:y + h, x:x + w] = 255
    return m


# ---- labelling and connectivity -------------------------------------------------

def test_label_mask_counts_and_dtype(truth):
    n, labels = label_mask(truth[0])
    assert n == 60 and labels.dtype == np.int32
    assert labels.max() == 60 and labels.min() == 0


def test_4_vs_8_connectivity():
    m = np.zeros((6, 6), np.uint8)
    m[1, 1] = m[2, 2] = m[3, 3] = 255          # a diagonal line
    assert label_mask(m, 8)[0] == 1
    assert label_mask(m, 4)[0] == 3
    c4, l4 = find_particles(m, connectivity=4)
    assert len(c4) == 3 and l4.max() == 3


def test_bad_connectivity():
    with pytest.raises(ValueError):
        label_mask(rect_mask(), 6)


# ---- find_particles ------------------------------------------------------------

def test_counts_true_particles(truth):
    mask, parts = truth
    contours, labels = find_particles(mask)
    assert len(contours) == len(parts) == 60
    assert labels.max() == 60


def test_contours_and_labels_agree(truth):
    contours, labels = find_particles(truth[0])
    for i in (0, 17, 59):
        redraw = np.zeros_like(truth[0])
        cv2.drawContours(redraw, contours, i, 255, thickness=-1)
        assert np.array_equal(redraw > 0, labels == i + 1)


def test_pixel_areas_match_answer_key(truth):
    mask, parts = truth
    contours, labels = find_particles(mask)
    df = basic_measurements(contours, labels)
    assert sorted(df.area_px.astype(int)) == sorted(p.area_px for p in parts)


def test_area_filter_inclusive_and_renumbered():
    m = rect_mask(boxes=((0, 0, 2, 5), (5, 5, 4, 4), (12, 2, 6, 6)))   # areas 10, 16, 36
    c, l = find_particles(m, min_area_px=16)
    assert len(c) == 2 and set(np.unique(l)) == {0, 1, 2}
    c, l = find_particles(m, min_area_px=0, max_area_px=16)
    assert len(c) == 2
    df = basic_measurements(c, l)
    assert list(df.area_px) == [10, 16] and list(df.id) == [1, 2]


def test_empty_mask():
    c, l = find_particles(np.zeros((10, 10), np.uint8))
    assert c == [] and l.max() == 0
    df = basic_measurements(c, l)
    assert len(df) == 0 and list(df.columns) == BASIC_COLUMNS


def test_holes_are_ignored_by_contour_but_not_by_pixel_area():
    m = rect_mask(boxes=((2, 2, 10, 10),))
    m[5:8, 5:8] = 0                             # a 3x3 hole
    c, l = find_particles(m)
    df = basic_measurements(c, l)
    assert len(c) == 1
    assert df.area_px[0] == 100 - 9             # pixels: hole excluded
    assert df.contour_area_px[0] == 81          # outer polygon 9x9: hole not subtracted


def test_contours_in_full_image_coordinates():
    m = rect_mask(shape=(40, 50), boxes=((30, 20, 6, 4),))
    c, _ = find_particles(m)
    x, y, w, h = cv2.boundingRect(c[0])
    assert (x, y, w, h) == (30, 20, 6, 4)


def test_particle_touching_border():
    m = rect_mask(boxes=((0, 0, 4, 3),))
    c, l = find_particles(m)
    assert basic_measurements(c, l).area_px[0] == 12


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        find_particles(np.zeros((5, 5, 3), np.uint8))
    with pytest.raises(TypeError):
        find_particles("mask.png")
    with pytest.raises(ValueError):
        find_particles(rect_mask(), min_area_px=-1)
    with pytest.raises(ValueError):
        find_particles(rect_mask(), min_area_px=10, max_area_px=5)


# ---- areas: shoelace, contourArea and Pick's theorem --------------------------

def test_shoelace_worked_example():
    # the example in the concepts doc: a 4x3 rectangle and a right triangle
    rect = np.array([[0, 0], [4, 0], [4, 3], [0, 3]])
    tri = np.array([[0, 0], [4, 0], [0, 3]])
    assert contour_area_shoelace(rect) == 12.0
    assert contour_area_shoelace(tri) == 6.0
    assert contour_area_shoelace(np.array([[0, 0], [1, 1]])) == 0.0


def test_shoelace_equals_opencv(truth):
    contours, _ = find_particles(truth[0])
    for c in contours:
        assert contour_area_shoelace(c) == pytest.approx(cv2.contourArea(c))


def test_square_pixel_vs_contour_area():
    c, l = find_particles(rect_mask(boxes=((2, 2, 3, 3),)))
    df = basic_measurements(c, l)
    assert df.area_px[0] == 9                    # 3x3 pixels
    assert df.contour_area_px[0] == 4            # polygon through the pixel centres: 2x2
    assert df.perimeter_px[0] == 8


def test_picks_theorem_links_pixel_and_contour_area(truth):
    """pixels = contour area + boundary points / 2 + 1, exactly, for hole-free particles."""
    _, labels = find_particles(truth[0])
    for pid in (1, 20, 40, 60):
        one = (labels == pid).astype(np.uint8)
        full, _ = cv2.findContours(one, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        b = len(full[0])
        assert one.sum() == cv2.contourArea(full[0]) + b / 2 + 1


def test_chain_approx_simple_keeps_area_and_perimeter(truth):
    _, labels = find_particles(truth[0])
    one = (labels == 5).astype(np.uint8)
    none, _ = cv2.findContours(one, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    simple, _ = cv2.findContours(one, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    assert len(simple[0]) < len(none[0])
    assert cv2.contourArea(simple[0]) == cv2.contourArea(none[0])
    assert cv2.arcLength(simple[0], True) == pytest.approx(cv2.arcLength(none[0], True))


# ---- basic_measurements ----------------------------------------------------------

def test_columns_and_types(truth):
    df = basic_measurements(*find_particles(truth[0]))
    assert list(df.columns) == BASIC_COLUMNS
    assert isinstance(df, pd.DataFrame)
    assert df.id.tolist() == list(range(1, 61))
    assert (df.area_px > df.contour_area_px).all()


def test_centroids_match_answer_key(truth):
    mask, parts = truth
    df = basic_measurements(*find_particles(mask))
    for p in parts:
        d = np.hypot(df.centroid_x - p.x, df.centroid_y - p.y)
        assert d.min() < 0.6                      # every true centre found within 0.6 px


def test_without_labels_falls_back_to_contour():
    c, l = find_particles(rect_mask(boxes=((2, 2, 5, 5),)))
    a = basic_measurements(c, l)
    b = basic_measurements(c)
    assert a.area_px[0] == 25 and b.area_px[0] == 16
    assert (a.centroid_x[0], a.centroid_y[0]) == (4.0, 4.0)
    assert (b.centroid_x[0], b.centroid_y[0]) == pytest.approx((4.0, 4.0))


def test_mismatched_labels_rejected(truth):
    c, l = find_particles(truth[0])
    with pytest.raises(ValueError):
        basic_measurements(c[:10], l)


# ---- draw_overlay ------------------------------------------------------------------

def test_overlay_is_rgb_and_input_untouched(truth):
    mask = truth[0]
    img = make_circles_image(seed=0)[0]
    before = img.copy()
    c, _ = find_particles(mask)
    out = draw_overlay(img, c)
    assert out.shape == (*img.shape, 3) and out.dtype == np.uint8
    assert np.array_equal(img, before)
    assert not np.array_equal(out, to_rgb_uint8(img))


def test_overlay_draws_on_the_boundary():
    m = rect_mask(shape=(30, 30), boxes=((10, 10, 8, 8),))
    c, _ = find_particles(m)
    out = draw_overlay(np.zeros((30, 30), np.uint8), c, labels=False, color=(255, 0, 0))
    red = (out[:, :, 0] == 255) & (out[:, :, 1] == 0)
    assert red[10, 10:18].all() and red[17, 10:18].all()      # top and bottom edges
    assert not red[13, 13]                                      # inside untouched


def test_overlay_handles_16bit_colour_and_empty():
    img16 = (np.arange(400, dtype=np.uint16).reshape(20, 20) * 100)
    assert draw_overlay(img16, []).shape == (20, 20, 3)
    bgr = np.zeros((20, 20, 3), np.uint8); bgr[..., 0] = 200    # blue in BGR
    assert draw_overlay(bgr, [])[0, 0, 2] == 200                # blue in RGB


def test_particle_colors_cycle():
    cols = particle_colors(30)
    assert cols.shape == (30, 3)
    assert np.array_equal(cols[0], cols[12])
    assert not np.array_equal(cols[0], cols[1])
