import json

import cv2
import numpy as np
import pytest

from psa.preprocess import (
    DEFAULT_CONFIG,
    correct_background,
    denoise,
    enhance_contrast,
    preprocess,
    to_gray,
)
from psa.synthetic import degrade, make_circles_image


@pytest.fixture(scope="module")
def clean():
    img, _ = make_circles_image(seed=0)
    return img


def shading(img, clean):
    """Brightness difference between background in the centre and in the corners."""
    h, w = img.shape
    bg = clean < 80
    centre = np.zeros_like(bg)
    centre[h // 4: 3 * h // 4, w // 4: 3 * w // 4] = True
    corners = np.zeros_like(bg)
    for ys in (slice(0, h // 6), slice(-h // 6, None)):
        for xs in (slice(0, w // 6), slice(-w // 6, None)):
            corners[ys, xs] = True
    return abs(float(img[bg & centre].mean()) - float(img[bg & corners].mean()))


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 10 * np.log10(255.0**2 / mse)


# ---- to_gray ---------------------------------------------------------------

def test_to_gray_bgr_weights():
    bgr = np.zeros((2, 2, 3), np.uint8)
    bgr[..., 1] = 200  # pure green
    g = to_gray(bgr)
    assert g.shape == (2, 2) and g.dtype == np.uint8
    assert g[0, 0] == round(0.587 * 200)


def test_to_gray_keeps_16bit_and_copies_gray():
    bgr16 = np.full((3, 3, 3), 40000, np.uint16)
    assert to_gray(bgr16).dtype == np.uint16
    gray = np.ones((3, 3), np.uint8)
    out = to_gray(gray)
    out[0, 0] = 9
    assert gray[0, 0] == 1  # input untouched


def test_to_gray_rejects_path():
    with pytest.raises(TypeError):
        to_gray("img.png")


# ---- denoise ---------------------------------------------------------------

def test_median_beats_gaussian_on_salt_and_pepper(clean):
    noisy = degrade(clean, salt_pepper=0.05, seed=1)
    p_med = psnr(denoise(noisy, "median", ksize=5), clean)
    p_gau = psnr(denoise(noisy, "gaussian", ksize=5), clean)
    assert p_med > p_gau > psnr(noisy, clean)


def test_bilateral_keeps_edges_sharper_than_gaussian():
    step = np.zeros((40, 40), np.uint8)
    step[:, 20:] = 200
    noisy = np.clip(step + np.random.default_rng(0).normal(0, 5, step.shape), 0, 255).astype(np.uint8)
    g = denoise(noisy, "gaussian", ksize=9, sigma=3)
    b = denoise(noisy, "bilateral", d=9, sigma_color=30, sigma_space=3)
    # contrast between the two pixels either side of the edge
    edge = lambda im: float(im[:, 20].mean()) - float(im[:, 19].mean())
    assert edge(b) > edge(g) + 50


@pytest.mark.parametrize("method", ["gaussian", "median", "bilateral"])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_denoise_keeps_shape_and_dtype(method, dtype):
    img = (np.random.default_rng(0).random((32, 48)) * (255 if dtype == np.uint8 else 1)).astype(dtype)
    if dtype == np.uint16:
        img = (np.random.default_rng(0).random((32, 48)) * 65535).astype(dtype)
    out = denoise(img, method)
    assert out.shape == img.shape and out.dtype == img.dtype


def test_denoise_colour():
    img = np.random.default_rng(0).integers(0, 255, (20, 20, 3), dtype=np.uint8)
    assert denoise(img, "bilateral").shape == (20, 20, 3)


def test_denoise_errors():
    img = np.zeros((10, 10), np.uint8)
    with pytest.raises(ValueError, match="Did you mean 'median'"):
        denoise(img, "medain")
    with pytest.raises(ValueError, match="odd"):
        denoise(img, "gaussian", ksize=4)
    with pytest.raises(ValueError, match="uint8"):
        denoise(img.astype(np.uint16), "median", ksize=7)


# ---- enhance_contrast ------------------------------------------------------

def test_numpy_equalize_matches_opencv(clean):
    from psa.preprocess import _equalize_numpy

    faint = degrade(clean, contrast=0.3)
    np.testing.assert_array_equal(_equalize_numpy(faint), cv2.equalizeHist(faint))


def test_equalize_spreads_histogram(clean):
    faint = degrade(clean, contrast=0.3)
    out = enhance_contrast(faint, "equalize")
    assert out.max() - out.min() > 2 * (int(faint.max()) - int(faint.min())) or out.max() == 255
    assert out.min() == 0 and out.max() == 255


def test_equalize_16bit_uses_full_range(clean):
    faint16 = (degrade(clean, contrast=0.3).astype(np.uint16) * 257)
    out = enhance_contrast(faint16, "equalize")
    assert out.dtype == np.uint16 and out.max() == 65535 and out.min() == 0


def test_clahe_increases_local_contrast(clean):
    faint = degrade(clean, contrast=0.3)
    out = enhance_contrast(faint, "clahe", clip_limit=3.0)
    assert out.dtype == np.uint8 and out.std() > faint.std()
    assert enhance_contrast(faint.astype(np.uint16) * 257, "clahe").dtype == np.uint16


def test_higher_clip_limit_means_more_contrast(clean):
    faint = degrade(clean, contrast=0.3, gaussian_noise=0.01)
    low = enhance_contrast(faint, "clahe", clip_limit=1.0).std()
    high = enhance_contrast(faint, "clahe", clip_limit=4.0).std()
    assert high > low


def test_stretch_any_dtype():
    f = np.linspace(0.2, 0.4, 100, dtype=np.float32).reshape(10, 10)
    out = enhance_contrast(f, "stretch", low_pct=0, high_pct=100)
    assert out.dtype == np.float32 and out.min() == pytest.approx(0) and out.max() == pytest.approx(1)


def test_contrast_colour_keeps_shape():
    img = np.random.default_rng(0).integers(60, 120, (16, 16, 3), dtype=np.uint8)
    assert enhance_contrast(img, "clahe").shape == (16, 16, 3)


def test_contrast_errors():
    with pytest.raises(TypeError, match="uint8 or uint16"):
        enhance_contrast(np.zeros((8, 8), np.float32), "clahe")
    with pytest.raises(ValueError, match="clip_limit"):
        enhance_contrast(np.zeros((8, 8), np.uint8), "clahe", clip_limit=0)
    with pytest.raises(ValueError, match="Choose one of"):
        enhance_contrast(np.zeros((8, 8), np.uint8), "hist")


# ---- correct_background ----------------------------------------------------

@pytest.mark.parametrize("method", ["opening", "blur"])
@pytest.mark.parametrize("mode", ["subtract", "divide"])
def test_background_flattens_vignetting(clean, method, mode):
    shaded = degrade(clean, vignetting=0.6, gradient=0.3)
    out = correct_background(shaded, kernel_size=101, method=method, mode=mode)
    assert out.dtype == np.uint8
    assert shading(shaded, clean) > 10          # the defect is really there
    assert shading(out, clean) < 0.3 * shading(shaded, clean)


def test_opening_keeps_particles(clean):
    out, bg = correct_background(clean, kernel_size=101, return_background=True)
    fg = clean > 180
    # background estimate must not contain the particles...
    assert bg[fg].mean() < 80
    # ...so they survive the correction with their contrast intact
    assert out[fg].mean() - out[~fg].mean() > 0.8 * (clean[fg].mean() - clean[~fg].mean())


def test_dark_particles_use_closing(clean):
    inverted = 255 - degrade(clean, vignetting=0.5)
    out = correct_background(inverted, kernel_size=101, particles="dark")
    assert shading(out, clean) < 0.2 * shading(inverted, clean)
    assert out[clean > 180].mean() < out[clean < 80].mean()  # still dark on bright


def test_background_errors():
    img = np.zeros((50, 50), np.uint8)
    with pytest.raises(ValueError, match="larger than the image"):
        correct_background(img, kernel_size=101)
    with pytest.raises(ValueError, match="odd"):
        correct_background(img, kernel_size=10)
    with pytest.raises(ValueError, match="bright"):
        correct_background(img, kernel_size=11, particles="white")


# ---- preprocess ------------------------------------------------------------

def test_preprocess_default_runs_all_steps(clean):
    bgr = cv2.cvtColor(degrade(clean, vignetting=0.5, salt_pepper=0.01), cv2.COLOR_GRAY2BGR)
    out, steps = preprocess(bgr, return_steps=True)
    assert list(steps) == ["input", "gray", "denoise", "background", "contrast"]
    assert out.shape == clean.shape and out.dtype == np.uint8


def test_preprocess_skips_missing_and_none_steps(clean):
    out, steps = preprocess(clean, {"denoise": {"method": "gaussian", "ksize": 3}, "contrast": None},
                            return_steps=True)
    assert list(steps) == ["input", "denoise"]
    np.testing.assert_array_equal(out, denoise(clean, "gaussian", ksize=3))


def test_preprocess_config_is_json_friendly_and_not_mutated(clean):
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))  # tuples become lists
    before = json.dumps(cfg)
    preprocess(clean, cfg)
    assert json.dumps(cfg) == before


def test_preprocess_config_errors(clean):
    with pytest.raises(ValueError, match="Did you mean 'denoise'"):
        preprocess(clean, {"denoyse": {}})
    with pytest.raises(TypeError, match=r"config\['contrast'\]"):
        preprocess(clean, {"contrast": {"method": "clahe", "clip": 2}})
    with pytest.raises(TypeError, match="dict of parameters"):
        preprocess(clean, {"denoise": "median"})
