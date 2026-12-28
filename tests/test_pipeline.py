"""Accuracy tests. The sample images have KNOWN answers (samples/ground_truth.json)."""
import json
import pathlib

import cv2
import numpy as np
import pytest

import generate_samples as gen                     # the synthetic image generator from samples/
from particle_analyzer import Config, analyze

SAMPLES = pathlib.Path(__file__).resolve().parents[1] / "samples"
TRUTH = json.loads((SAMPLES / "ground_truth.json").read_text())


def load(name):
    return cv2.imread(str(SAMPLES / name))


# ---------------------------------------------------------------- measurement
@pytest.mark.parametrize("r", [8, 17, 30])
def test_single_circle_diameter(r):
    img = gen.render([(320, 240, float(r))], noise=0, seed=0)
    res = analyze(img, Config(method="contours"))
    assert len(res.table) == 1
    assert res.table.equiv_diameter_px.iloc[0] == pytest.approx(2 * r, rel=0.05)
    assert res.table.aspect_ratio.iloc[0] < 1.1


def test_ellipse_aspect_ratio():
    pic = np.full((300, 300), 200, np.uint8)
    cv2.ellipse(pic, (150, 150), (60, 30), 0, 0, 360, 50, -1, cv2.LINE_AA)
    res = analyze(pic, Config(method="contours"))
    assert res.table.aspect_ratio.iloc[0] == pytest.approx(2.0, rel=0.08)


def test_calibration_lengths_linear_areas_squared():
    img = gen.render([(320, 240, 20.0)], noise=0, seed=0)
    px = analyze(img, Config(method="contours")).table
    cal = analyze(img, Config(method="contours", um_per_px=0.5, unit="um")).table
    assert cal["equiv_diameter_um"].iloc[0] == pytest.approx(px.equiv_diameter_px.iloc[0] * 0.5, rel=1e-3)
    assert cal["area_um2"].iloc[0] == pytest.approx(px.area_px.iloc[0] * 0.25, rel=1e-3)


# ---------------------------------------------------------------- segmentation
@pytest.mark.parametrize("name", ["01_separated.png", "03_light_on_dark.png", "04_noisy.png",
                                  "06_bimodal_sizes.png", "07_irregular_ellipses.png"])
def test_separated_particles_counted_exactly(name):
    assert len(analyze(load(name), Config()).table) == TRUTH[name]["count"]


def test_uneven_light_needs_adaptive():
    name = "05_uneven_illumination.png"
    assert len(analyze(load(name), Config(threshold="adaptive")).table) == TRUTH[name]["count"]


@pytest.mark.parametrize("name", ["01_separated.png", "03_light_on_dark.png", "06_bimodal_sizes.png"])
def test_median_diameter_within_5_percent(name):
    res = analyze(load(name), Config())
    assert res.table.equiv_diameter_px.median() == pytest.approx(TRUTH[name]["median_diameter_px"], rel=0.05)


def test_watershed_beats_contours_on_touching_particles():
    name = "02_touching_overlapping.png"
    truth = TRUTH[name]["count"]
    contours = len(analyze(load(name), Config(method="contours")).table)
    ws = analyze(load(name), Config(method="watershed"))
    assert abs(len(ws.table) - truth) < abs(contours - truth)
    assert abs(len(ws.table) - truth) <= 2
    assert ws.n_split > 0


def test_dense_overlap_is_reasonable():
    name = "08_dense_overlap.png"
    n = len(analyze(load(name), Config()).table)
    assert 0.85 * TRUTH[name]["count"] <= n <= 1.05 * TRUTH[name]["count"]


# ---------------------------------------------------------------- filters and edge cases
def test_min_area_filters_specks():
    img = gen.render([(100, 100, 3.0), (300, 200, 20.0)], noise=0)
    assert len(analyze(img, Config(method="contours", min_area_px=5)).table) == 2
    assert len(analyze(img, Config(method="contours", min_area_px=100)).table) == 1


def test_exclude_border():
    img = gen.render([(5, 240, 15.0), (320, 240, 15.0)], noise=0)
    assert len(analyze(img, Config(method="contours")).table) == 2
    assert len(analyze(img, Config(method="contours", exclude_border=True)).table) == 1


def test_blank_image_gives_empty_table():
    assert analyze(np.full((200, 200, 3), 128, np.uint8), Config()).table.empty


def test_big_image_is_shrunk_but_sizes_stay_correct():
    img = gen.render([(320, 240, 20.0)], noise=0)
    big = cv2.resize(img, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)     # particle radius is now 80 px
    res = analyze(big, Config(method="contours", um_per_px=1.0, unit="um", max_side=1000))
    assert res.scale < 1
    assert res.table["equiv_diameter_um"].iloc[0] == pytest.approx(160, rel=0.06)


def test_grayscale_and_bgra_input():
    gray = load("01_separated.png")[:, :, 0]
    bgra = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGRA)
    n = TRUTH["01_separated.png"]["count"]
    assert len(analyze(gray, Config()).table) == n
    assert len(analyze(bgra, Config()).table) == n