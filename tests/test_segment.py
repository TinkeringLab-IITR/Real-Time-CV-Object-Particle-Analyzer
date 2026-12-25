import cv2
import numpy as np
import pytest

from psa.preprocess import denoise
from psa.segment import (
    METHODS,
    between_class_variance,
    clear_border,
    fill_holes,
    guess_invert,
    local_threshold_map,
    mask_iou,
    otsu_threshold,
    threshold,
    triangle_threshold,
)
from psa.synthetic import degrade, make_circles_image


def truth_mask(**kw):
    """Exact particle mask: the same particles drawn with no blur and no noise."""
    img, _ = make_circles_image(noise_std=0, blur_sigma=0, **kw)
    return np.where(img > 127, 255, 0).astype(np.uint8)


@pytest.fixture(scope="module")
def clean():
    return make_circles_image(seed=0)[0]


@pytest.fixture(scope="module")
def truth():
    return truth_mask(seed=0)


@pytest.fixture(scope="module")
def uneven(clean):
    """Strong vignetting + gradient + low contrast: no single T works."""
    img = degrade(clean, vignetting=0.7, gradient=0.8, contrast=0.5, gaussian_noise=0.02, seed=1)
    return denoise(img, "median", 5)


# ---- output contract --------------------------------------------------------

@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("invert", [False, True])
def test_mask_is_uint8_0_255(clean, method, invert):
    params = {"value": 128} if method == "manual" else {}
    mask, t = threshold(clean, method, invert=invert, **params)
    assert mask.dtype == np.uint8 and mask.shape == clean.shape
    assert set(np.unique(mask)) <= {0, 255}
    if method == "adaptive":
        assert t is None
    else:
        assert isinstance(t, int)


def test_invert_flips_global_masks(clean):
    for method, params in [("otsu", {}), ("triangle", {}), ("manual", {"value": 100})]:
        a, ta = threshold(clean, method, **params)
        b, tb = threshold(clean, method, invert=True, **params)
        assert ta == tb  # the threshold does not depend on polarity
        assert np.array_equal(a, 255 - b)


def test_rule_is_strictly_greater():
    img = np.array([[9, 10, 11]], np.uint8)
    mask, t = threshold(img, "manual", value=10)
    assert t == 10 and mask.tolist() == [[0, 0, 255]]
    mask, _ = threshold(img, "manual", value=10, invert=True)
    assert mask.tolist() == [[255, 255, 0]]


# ---- Otsu -------------------------------------------------------------------

def test_otsu_worked_example_from_the_notes():
    # the 7-level histogram worked by hand in docs/stage3_concepts.md
    hist = np.array([2, 4, 2, 1, 1, 4, 6])
    sb = between_class_variance(hist)
    assert int(np.argmax(sb)) == 3
    assert sb[3] == pytest.approx(175561 / 39600)   # 4.4334
    assert sb[2] == pytest.approx(867 / 200)        # 4.335
    assert sb[-1] == 0.0  # everything in one class is not a split


def test_triangle_worked_example_from_the_notes():
    hist = np.array([0, 2, 12, 6, 3, 2, 1, 1, 1, 0])
    img = np.repeat(np.arange(10), hist).astype(np.uint8)[None, :]
    assert triangle_threshold(img) == 5


def test_between_class_variance_matches_direct_formula():
    rng = np.random.default_rng(1)
    hist = rng.integers(0, 50, 32).astype(float)
    sb = between_class_variance(hist)
    p = hist / hist.sum()
    lv = np.arange(32)
    for t in range(31):
        w0, w1 = p[: t + 1].sum(), p[t + 1:].sum()
        if w0 == 0 or w1 == 0:
            continue
        mu0 = (p[: t + 1] * lv[: t + 1]).sum() / w0
        mu1 = (p[t + 1:] * lv[t + 1:]).sum() / w1
        assert sb[t] == pytest.approx(w0 * w1 * (mu0 - mu1) ** 2)


def _test_images():
    rng = np.random.default_rng(0)
    clean = make_circles_image(seed=0)[0]
    return [
        clean,
        255 - clean,
        make_circles_image(n_particles=5, seed=3)[0],
        degrade(clean, vignetting=0.6, gradient=0.3, gaussian_noise=0.05),
        rng.integers(0, 256, (40, 50)).astype(np.uint8),
    ]


@pytest.mark.parametrize("i", range(5))
def test_otsu_and_triangle_match_opencv(i):
    img = _test_images()[i]
    t_cv, _ = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    assert otsu_threshold(img) == int(t_cv)
    t_cv, _ = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_TRIANGLE)
    assert triangle_threshold(img) == int(t_cv)
    mask, _ = threshold(img, "otsu")
    _, ref = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    assert np.array_equal(mask, ref)


def test_otsu_on_clean_image_is_near_perfect(clean, truth):
    mask, t = threshold(clean, "otsu")
    assert 100 < t < 150
    assert mask_iou(mask, truth) > 0.99


def test_otsu_works_on_16bit_and_float(clean, truth):
    img16 = make_circles_image(seed=0, bit_depth=16)[0]
    m16, t16 = threshold(img16, "otsu")
    assert img16.dtype == np.uint16 and 100 * 257 < t16 < 150 * 257
    assert mask_iou(m16, truth) > 0.99
    imgf = clean.astype(np.float32) / 255
    mf, tf = threshold(imgf, "otsu")
    assert isinstance(tf, float) and 0.35 < tf < 0.6
    assert mask_iou(mf, truth) > 0.99


def test_flat_image_gives_empty_mask():
    img = np.full((20, 20), 77, np.uint8)
    for method in ("otsu", "triangle"):
        for invert in (False, True):
            mask, _ = threshold(img, method, invert=invert)
            assert not mask.any()


# ---- triangle ---------------------------------------------------------------

def test_triangle_beats_otsu_on_skewed_noisy_histogram():
    # 6 particles cover ~1 % of the image: background peak + tiny tail
    img = degrade(make_circles_image(seed=5, n_particles=6)[0], contrast=0.5, gaussian_noise=0.06, seed=2)
    gt = truth_mask(seed=5, n_particles=6)
    otsu_iou = mask_iou(threshold(img, "otsu")[0], gt)
    tri_iou = mask_iou(threshold(img, "triangle")[0], gt)
    assert otsu_iou < 0.1 < 0.6 < tri_iou


def test_triangle_handles_tail_on_either_side(clean):
    a = triangle_threshold(clean)
    b = triangle_threshold(255 - clean)
    # mirrored image -> mirrored threshold (within one grey level)
    assert abs((255 - b) - a) <= 1


# ---- adaptive ---------------------------------------------------------------

def test_adaptive_matches_opencv_mean():
    img = _test_images()[3]
    for invert, cv_type, c_cv in [(False, cv2.THRESH_BINARY, -7), (True, cv2.THRESH_BINARY_INV, 7)]:
        ref = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv_type, 31, c_cv)
        mine, _ = threshold(img, "adaptive", invert=invert, block_size=31, C=7, adaptive_method="mean")
        assert np.array_equal(mine, ref)


def test_adaptive_close_to_opencv_gaussian():
    img = _test_images()[3]
    ref = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, -7)
    mine, _ = threshold(img, "adaptive", block_size=31, C=7, adaptive_method="gaussian")
    assert np.mean(mine != ref) < 0.005


def test_adaptive_rescues_uneven_lighting(uneven, truth):
    otsu_iou = mask_iou(threshold(uneven, "otsu")[0], truth)
    ada_iou = mask_iou(threshold(uneven, "adaptive", block_size=101, C=10)[0], truth)
    assert otsu_iou < 0.8 and ada_iou > 0.95


def test_adaptive_small_block_hollows_big_particles(uneven, truth):
    small = mask_iou(threshold(uneven, "adaptive", block_size=15, C=10)[0], truth)
    big = mask_iou(threshold(uneven, "adaptive", block_size=101, C=10)[0], truth)
    assert small < big - 0.3


def test_local_threshold_map_offsets(clean):
    up = local_threshold_map(clean, 31, C=10, adaptive_method="mean")
    down = local_threshold_map(clean, 31, C=10, adaptive_method="mean", invert=True)
    assert up.dtype == np.float32 and up.shape == clean.shape
    assert np.allclose(up - down, 20)


def test_adaptive_16bit(truth):
    img16 = make_circles_image(seed=0, bit_depth=16)[0]
    mask, t = threshold(img16, "adaptive", block_size=101, C=20 * 257)
    assert t is None and mask_iou(mask, truth) > 0.9


# ---- polarity ---------------------------------------------------------------

def test_dark_particles_with_invert(clean, truth):
    dark = 255 - clean  # dark particles on a light background
    assert guess_invert(dark) is True
    assert guess_invert(clean) is False
    mask, _ = threshold(dark, "otsu", invert=True)
    assert mask_iou(mask, truth) > 0.99
    wrong, _ = threshold(dark, "otsu")  # forgot invert: background becomes "particle"
    assert mask_iou(wrong, truth) < 0.1


# ---- helpers ----------------------------------------------------------------

def test_fill_holes_fills_ring_but_not_open_c():
    m = np.zeros((40, 80), np.uint8)
    cv2.circle(m, (20, 20), 12, 255, 2)          # closed ring: transparent crystal rim
    cv2.ellipse(m, (60, 20), (12, 12), 0, 40, 360, 255, 2)  # open "C": not a hole
    out = fill_holes(m)
    assert out[20, 20] == 255   # ring centre filled
    assert out[20, 60] == 0     # C centre leaks to the outside, so it stays
    assert set(np.unique(out)) <= {0, 255}
    assert np.all(out[m > 0] == 255)


def test_clear_border():
    m = np.zeros((30, 30), np.uint8)
    m[0:5, 10:15] = 255      # touches the top edge
    m[12:18, 12:18] = 255    # inside
    m[25:28, 2:5] = 255      # 2 px from the left edge
    out = clear_border(m)
    assert not out[0:5, 10:15].any() and out[12:18, 12:18].all() and out[25:28, 2:5].all()
    out2 = clear_border(m, buffer=2)
    assert not out2[25:28, 2:5].any() and out2[12:18, 12:18].all()


def test_mask_iou():
    a = np.zeros((4, 4), np.uint8)
    b = a.copy()
    assert mask_iou(a, b) == 1.0
    a[:2] = 255
    b[1:3] = 255
    assert mask_iou(a, b) == pytest.approx(4 / 12)


# ---- errors -----------------------------------------------------------------

def test_errors(clean):
    with pytest.raises(ValueError, match="Did you mean 'otsu'"):
        threshold(clean, "otsuu")
    with pytest.raises(TypeError, match="needs value"):
        threshold(clean, "manual")
    with pytest.raises(TypeError, match="does not take"):
        threshold(clean, "otsu", block_size=11)
    with pytest.raises(ValueError, match="odd"):
        threshold(clean, "adaptive", block_size=10)
    with pytest.raises(ValueError, match="to_gray"):
        threshold(np.zeros((5, 5, 3), np.uint8))
    with pytest.raises(ValueError, match="bins only applies"):
        threshold(clean, "otsu", bins=64)
    with pytest.raises(TypeError, match="invert"):
        threshold(clean, invert="yes")
