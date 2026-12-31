"""Stage 4 tests: structuring elements, erosion/dilation, opening/closing, size filter, refine_mask."""

import cv2
import numpy as np
import pytest

from psa.preprocess import denoise
from psa.segment import (
    KERNEL_SHAPES,
    MORPH_OPS,
    REFINE_DEFAULTS,
    clean_mask,
    count_components,
    make_kernel,
    mask_iou,
    morph,
    refine_mask,
    remove_small_objects,
    threshold,
)
from psa.synthetic import degrade, make_circles_image


def truth_mask(**kw):
    img, _ = make_circles_image(noise_std=0, blur_sigma=0, **kw)
    return np.where(img > 127, 255, 0).astype(np.uint8)


def square(size=15, side=5, at=5):
    m = np.zeros((size, size), np.uint8)
    m[at:at + side, at:at + side] = 255
    return m


@pytest.fixture(scope="module")
def truth():
    return truth_mask(seed=0)


@pytest.fixture(scope="module")
def noisy_mask():
    """Otsu mask of a noisy, low-contrast image: thousands of specks around 60 particles."""
    clean, _ = make_circles_image(seed=0)
    noisy = degrade(clean, contrast=0.6, gaussian_noise=0.08, salt_pepper=0.01, seed=1)
    return threshold(noisy)[0]


# ---- kernels ------------------------------------------------------------------

@pytest.mark.parametrize("shape", KERNEL_SHAPES)
@pytest.mark.parametrize("k", [1, 3, 5, 7])
def test_kernel_is_odd_square_and_symmetric(shape, k):
    kern = make_kernel(k, shape)
    assert kern.shape == (k, k) and kern.dtype == np.uint8
    assert set(np.unique(kern)) <= {0, 1}
    assert kern[k // 2, k // 2] == 1                      # has a centre
    assert np.array_equal(kern, kern[::-1, ::-1])          # point-symmetric
    assert np.array_equal(kern, kern.T)


def test_disc_area_close_to_pi_r2():
    for k in (7, 11, 21):
        r = k // 2
        assert abs(make_kernel(k).sum() / (np.pi * r * r) - 1) < 0.06


def test_kernel_sizes_order():
    # rect is the full square, ellipse is a disc inside it, cross the thinnest
    assert make_kernel(7, "rect").sum() == 49
    assert make_kernel(7, "cross").sum() == 13
    assert 13 < make_kernel(7, "ellipse").sum() < 49


@pytest.mark.parametrize("bad", [2, 4, 0])
def test_even_or_zero_ksize_rejected(bad):
    with pytest.raises(ValueError):
        make_kernel(bad)


def test_unknown_shape_suggests():
    with pytest.raises(ValueError, match="ellipse"):
        make_kernel(3, "elipse")


# ---- erosion / dilation by hand ----------------------------------------------

def test_erode_square_by_one_pixel_each_side():
    out = morph(square(side=5), "erode", 3, kernel_shape="rect")
    assert np.array_equal(out, square(side=3, at=6))


def test_dilate_square_by_one_pixel_each_side():
    out = morph(square(side=5), "dilate", 3, kernel_shape="rect")
    assert np.array_equal(out, square(side=7, at=4))


def test_iterations_equal_bigger_kernel_for_rect():
    m = square(size=25, side=11, at=7)
    twice = morph(m, "erode", 3, iterations=2, kernel_shape="rect")
    once5 = morph(m, "erode", 5, kernel_shape="rect")
    assert np.array_equal(twice, once5)


def test_matches_opencv_directly(truth):
    k = make_kernel(5, "ellipse")
    assert np.array_equal(morph(truth, "erode", 5), cv2.erode(truth, k))
    assert np.array_equal(morph(truth, "dilate", 5), cv2.dilate(truth, k))


def test_duality_away_from_border(truth):
    """Eroding the particles = dilating the background (inside the image)."""
    er = morph(truth, "erode", 5)
    dil_bg = morph(255 - truth, "dilate", 5)
    inner = (slice(5, -5), slice(5, -5))
    assert np.array_equal(er[inner], (255 - dil_bg)[inner])


@pytest.mark.parametrize("op", MORPH_OPS)
def test_output_contract(truth, op):
    out = morph(truth, op, 3)
    assert out.dtype == np.uint8 and out.shape == truth.shape
    assert set(np.unique(out)) <= {0, 255}


def test_accepts_bool_and_01_masks(truth):
    ref = morph(truth, "open", 5)
    assert np.array_equal(morph(truth > 0, "open", 5), ref)
    assert np.array_equal(morph((truth > 0).astype(np.uint8), "open", 5), ref)


# ---- opening / closing properties ---------------------------------------------

def test_opening_and_closing_are_idempotent(truth):
    o = morph(truth, "open", 5)
    c = morph(truth, "close", 5)
    assert np.array_equal(morph(o, "open", 5), o)
    assert np.array_equal(morph(c, "close", 5), c)


def test_opening_inside_closing_outside(truth):
    """open(X) is a subset of X, which is a subset of close(X)."""
    o, c = morph(truth, "open", 7) > 0, morph(truth, "close", 7) > 0
    x = truth > 0
    assert not (o & ~x).any()
    assert not (x & ~c).any()


def test_opening_removes_specks_keeps_disc_area():
    m = np.zeros((80, 80), np.uint8)
    cv2.circle(m, (40, 40), 15, 255, -1)
    area = np.count_nonzero(m)
    m[5, 5] = m[70, 10] = m[10, 70] = 255
    m[60:62, 60:62] = 255
    out = morph(m, "open", 5)
    assert count_components(out) == 1
    assert abs(np.count_nonzero(out) - area) / area < 0.01


def test_opening_rounds_square_corners():
    m = square(size=40, side=20, at=10)
    out = morph(m, "open", 7, kernel_shape="ellipse")
    assert np.count_nonzero(out) < 400            # corners lost
    assert out[20, 20] == 255 and out[10, 10] == 0
    assert np.array_equal(morph(m, "open", 7, kernel_shape="rect"), m)  # a square fits a square


def test_closing_fills_pinhole_and_gap():
    m = square(size=30, side=16, at=7)
    m[14, 14] = 0                                  # pinhole
    m[7:23, 15] = 0                                # 1 px crack splitting it in two
    assert count_components(m) == 2
    out = morph(m, "close", 3, kernel_shape="rect")
    assert count_components(out) == 1
    assert np.array_equal(out, square(size=30, side=16, at=7))


def test_closing_merges_close_neighbours(truth):
    """Particles are only 3 px apart: a 5 px closing glues some together (the count bias)."""
    assert count_components(truth) == 60
    assert count_components(morph(truth, "close", 5)) < 60


def test_clean_mask_zero_skips(truth):
    assert np.array_equal(clean_mask(truth, 0, 0), truth)
    assert np.array_equal(clean_mask(truth, 1, 1), truth)
    assert np.array_equal(clean_mask(truth, 5, 0), morph(truth, "open", 5))


def test_clean_mask_order_is_open_then_close():
    m = square(size=30, side=10, at=10)
    m[8, 15] = 255                                 # speck 2 px above the particle
    out = clean_mask(m, 3, 7, kernel_shape="rect")
    # open first removes the speck; closing it onto the particle would have grown a bump
    assert np.array_equal(out, square(size=30, side=10, at=10))


# ---- size filter and counting -------------------------------------------------

def test_remove_small_objects_threshold_is_inclusive():
    m = np.zeros((20, 40), np.uint8)
    m[2:4, 2:7] = 255      # 10 px
    m[10:13, 10:14] = 255  # 12 px
    m[5:10, 25:35] = 255   # 50 px
    assert count_components(remove_small_objects(m, 10)) == 3
    assert count_components(remove_small_objects(m, 11)) == 2
    assert count_components(remove_small_objects(m, 51)) == 0
    kept = remove_small_objects(m, 12)
    assert np.array_equal(kept[5:10, 25:35], m[5:10, 25:35])   # kept blobs unchanged


def test_remove_small_objects_connectivity():
    m = np.zeros((10, 10), np.uint8)
    m[2, 2] = m[3, 3] = m[4, 4] = 255              # a diagonal line, 3 px
    assert count_components(remove_small_objects(m, 3, connectivity=8)) == 1
    assert count_components(remove_small_objects(m, 3, connectivity=4)) == 0


def test_count_components(truth):
    assert count_components(truth) == 60
    assert count_components(np.zeros((5, 5), np.uint8)) == 0
    with pytest.raises(ValueError):
        count_components(truth, connectivity=6)


# ---- the convenience chain ----------------------------------------------------

def test_refine_mask_recovers_true_count(noisy_mask, truth):
    assert count_components(noisy_mask) > 1000            # specks everywhere
    out = refine_mask(noisy_mask)
    assert count_components(out) == 60
    assert mask_iou(out, truth) > 0.9


def test_refine_after_denoise_is_close_to_truth(truth):
    clean, _ = make_circles_image(seed=0)
    noisy = degrade(clean, contrast=0.6, gaussian_noise=0.08, salt_pepper=0.01, seed=1)
    mask = refine_mask(threshold(denoise(noisy, "median", 3))[0])
    assert count_components(mask) == 60
    assert mask_iou(mask, truth) > 0.93


def test_refine_drops_border_particles(truth):
    crop = np.ascontiguousarray(truth[90:346, 90:346])
    kept = refine_mask(crop, 0, 0, min_area_px=0)
    assert count_components(kept) < count_components(crop)
    assert np.array_equal(refine_mask(crop, 0, 0, min_area_px=0, drop_border=False), crop)


def test_refine_fills_transparent_rings():
    m = np.zeros((60, 60), np.uint8)
    cv2.circle(m, (30, 30), 15, 255, 3)            # a rim only
    m[29:32, 43:48] = 0                            # with a 3 px gap
    filled = refine_mask(m, close_ksize=7, drop_border=False)
    assert filled[30, 30] == 255
    for k in (0, 5):                               # too small to seal a 3 px gap:
        assert refine_mask(m, close_ksize=k, drop_border=False)[30, 30] == 0   # the flood gets in


def test_refine_defaults_match_signature():
    import inspect
    sig = inspect.signature(refine_mask)
    for k, v in REFINE_DEFAULTS.items():
        assert sig.parameters[k].default == v


@pytest.mark.parametrize("fn", [clean_mask, remove_small_objects, refine_mask, count_components])
def test_rejects_colour_or_non_array(fn):
    with pytest.raises((TypeError, ValueError)):
        fn(np.zeros((5, 5, 3), np.uint8))
    with pytest.raises(TypeError):
        fn("mask.png")


def test_bad_parameters():
    m = square()
    with pytest.raises(ValueError, match="open"):
        morph(m, "opne")
    with pytest.raises(ValueError):
        morph(m, "open", iterations=0)
    with pytest.raises(TypeError):
        clean_mask(m, open_ksize=3.0)
    with pytest.raises(ValueError):
        remove_small_objects(m, -1)
