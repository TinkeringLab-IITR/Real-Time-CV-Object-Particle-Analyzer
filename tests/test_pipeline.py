"""Stage 5 tests: analyze_image end to end and its config handling."""

import numpy as np
import pytest

from psa.pipeline import DEFAULT_CONFIG, AnalysisResult, analyze_image, make_config
from psa.synthetic import degrade, make_circles_image


@pytest.fixture(scope="module")
def clean():
    return make_circles_image(seed=0)


def test_counts_clean_image(clean):
    img, parts = clean
    res = analyze_image(img)
    assert isinstance(res, AnalysisResult)
    assert len(res.df) == len(parts) == 60
    assert res.overlay.shape == (*img.shape, 3)
    assert set(np.unique(res.mask)) <= {0, 255}
    assert res.labels.max() == 60 and len(res.contours) == 60


def test_total_area_close_to_truth(clean):
    img, parts = clean
    res = analyze_image(img)
    true_total = sum(p.area_px for p in parts)
    assert abs(res.df.area_px.sum() / true_total - 1) < 0.02


@pytest.mark.parametrize("kind", ["noisy", "uneven"])
def test_robust_to_degraded_images(clean, kind):
    img, parts = clean
    if kind == "noisy":
        img = degrade(img, contrast=0.6, gaussian_noise=0.08, salt_pepper=0.01, seed=1)
    else:
        img = degrade(img, vignetting=0.6, gradient=0.6, gaussian_noise=0.03, seed=2)
    assert len(analyze_image(img).df) == 60


def test_dark_particles_with_polarity(clean):
    img, _ = clean
    dark = 255 - img
    assert len(analyze_image(dark, {"polarity": "dark"}).df) == 60
    res = analyze_image(dark, {"polarity": "auto"})
    assert res.config["polarity"] == "dark" and len(res.df) == 60
    assert len(analyze_image(dark).df) != 60     # wrong polarity gives nonsense


def test_from_file_and_colour(tmp_path, clean):
    import cv2
    img, _ = clean
    p = tmp_path / "c.png"
    cv2.imwrite(str(p), cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    assert len(analyze_image(p).df) == 60
    assert len(analyze_image(str(p)).df) == 60


def test_no_particles_gives_empty_table():
    res = analyze_image(np.full((100, 100), 30, np.uint8))
    assert len(res.df) == 0 and "area_px" in res.df.columns


def test_small_image_shrinks_background_kernel():
    img, parts = make_circles_image(height=80, width=90, n_particles=5, mean_diameter=12, seed=3)
    res = analyze_image(img)
    assert res.config["preprocess"]["background"]["kernel_size"] == 79
    assert len(res.df) == len(parts)


def test_make_config_merges_one_level():
    cfg = make_config({"refine": {"open_ksize": 5}})
    assert cfg["refine"]["open_ksize"] == 5
    assert cfg["refine"]["close_ksize"] == DEFAULT_CONFIG["refine"]["close_ksize"]
    assert DEFAULT_CONFIG["refine"]["open_ksize"] == 3        # defaults not modified


def test_new_threshold_method_drops_old_params():
    cfg = make_config({"threshold": {"method": "adaptive", "block_size": 101}})
    assert cfg["threshold"] == {"method": "adaptive", "block_size": 101}


def test_adaptive_threshold_runs(clean):
    res = analyze_image(clean[0], {"threshold": {"method": "adaptive", "block_size": 151, "C": 10}})
    assert res.threshold is None and 55 <= len(res.df) <= 65


def test_preprocess_step_can_be_switched_off(clean):
    res = analyze_image(clean[0], {"preprocess": {"background": None}})
    assert len(res.df) == 60


@pytest.mark.parametrize("bad, err", [
    ({"tresholds": {}}, KeyError),
    ({"refine": {"open_size": 3}}, KeyError),
    ({"particles": {"min_area": 3}}, KeyError),
    ({"polarity": "black"}, ValueError),
    ({"threshold": {"invert": True}}, KeyError),
    ({"refine": None}, ValueError),
    ("otsu", TypeError),
])
def test_bad_configs_are_rejected(bad, err):
    with pytest.raises(err):
        make_config(bad)


def test_bad_image_type():
    with pytest.raises(TypeError):
        analyze_image([[0, 1], [1, 0]])
