import numpy as np
import pytest

from scripts.validate_sizes import MEDIAN, SPREAD, coverage, d_value_errors, true_d_value

NOTHING = np.array([])


def test_one_error_per_photo_with_its_sign():
    true = np.array([10.0, 20.0, 30.0])
    errors = d_value_errors([(true * 1.1, true), (true * 0.8, true)], 50, "number")
    assert errors == pytest.approx([0.1, -0.2])


def test_photos_without_a_d_value_are_left_out():
    some = np.array([10.0, 20.0])
    assert d_value_errors([(NOTHING, some), (some, NOTHING), (some, some)], 50, "volume") == [0]


def test_the_true_d_values_agree_with_the_formula():
    assert true_d_value(50, "number") == pytest.approx(MEDIAN, rel=0.005)
    by_volume = MEDIAN * np.exp(3 * SPREAD**2)  # Hatch-Choate, see Day 6
    assert true_d_value(50, "volume") == pytest.approx(by_volume, rel=0.01)


def test_the_uncertainty_of_the_number_d50_is_honest():
    once, twice = coverage(100, 50, "number", samples=200)
    assert once == pytest.approx(0.68, abs=0.1)
    assert twice == pytest.approx(0.95, abs=0.05)


def test_the_uncertainty_of_the_volume_d90_is_too_small_for_100_particles():
    once, _ = coverage(100, 90, "volume", samples=200)
    assert once < 0.6  # the reason for VOLUME_D90_NOTE
