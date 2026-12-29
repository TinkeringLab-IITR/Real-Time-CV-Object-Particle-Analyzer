"""Tests for the distribution maths and the CSV export."""
import io
import pathlib

import cv2
import numpy as np
import pandas as pd
import pytest

from particle_analyzer import Config, analyze
from particle_analyzer.psd import cumulative_curve, histogram, percentile, summarize
from particle_analyzer.report import particles_csv, summary_csv

SAMPLES = pathlib.Path(__file__).resolve().parents[1] / "samples"


def test_number_d50_is_the_median():
    d = np.random.default_rng(0).normal(30, 5, 501)
    assert percentile(d, 50) == pytest.approx(np.median(d), rel=0.01)


def test_cumulative_curve_only_goes_up():
    _, cum = cumulative_curve(np.random.default_rng(1).uniform(5, 50, 200), "volume")
    assert np.all(np.diff(cum) >= 0) and 0 < cum[0] and cum[-1] < 100


def test_volume_basis_favours_large_particles():
    d = [10, 10, 10, 30]
    assert percentile(d, 50, "number") == pytest.approx(10)
    assert percentile(d, 50, "volume") > 25


def test_histogram_adds_up_to_100():
    _, pct = histogram(np.random.default_rng(2).uniform(5, 50, 300), 15, "area")
    assert pct.sum() == pytest.approx(100.0)


def test_empty_input():
    assert summarize([]) == {}


def test_csv_files_can_be_read_back():
    res = analyze(cv2.imread(str(SAMPLES / "01_separated.png")), Config(um_per_px=0.5, unit="um"))
    back = pd.read_csv(io.BytesIO(particles_csv(res.table)))
    assert len(back) == len(res.table) and "equiv_diameter_um" in back.columns
    summ = pd.read_csv(io.BytesIO(summary_csv(res.table, res.cfg)))
    assert list(summ.basis) == ["number", "area", "volume"]