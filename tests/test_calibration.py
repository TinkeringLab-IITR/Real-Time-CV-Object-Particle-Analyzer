import math

import numpy as np
import pytest

from particle_analyzer.calibration import Calibration


def test_a_scale_bar_gives_microns_per_pixel():
    calibration = Calibration.from_scale_bar(bar_pixels=200, bar_microns=100)
    assert calibration.microns_per_pixel == 0.5
    assert calibration.length(30) == 15.0


def test_lengths_and_areas_of_many_particles_at_once():
    calibration = Calibration(microns_per_pixel=0.5)
    assert calibration.length(np.array([10, 20])) == pytest.approx([5, 10])
    assert calibration.area(np.array([4, 100])) == pytest.approx([1, 25])  # 0.5 µm squared


def test_a_single_number_comes_back_as_a_plain_float():
    assert type(Calibration(2.0).length(3)) is float
    assert type(Calibration(2.0).area(3)) is float


def test_reading_error_of_the_two_ends():
    calibration = Calibration.from_scale_bar(bar_pixels=200, bar_microns=100, end_error_pixels=1)
    assert calibration.relative_uncertainty == pytest.approx(math.sqrt(2) / 200)  # about 0.7%


def test_a_longer_bar_gives_a_smaller_uncertainty():
    short = Calibration.from_scale_bar(50, 25)
    long = Calibration.from_scale_bar(500, 250)
    assert short.microns_per_pixel == long.microns_per_pixel
    assert long.relative_uncertainty == pytest.approx(short.relative_uncertainty / 10)


def test_error_of_the_bar_itself_adds_in_quadrature():
    calibration = Calibration.from_scale_bar(
        bar_pixels=1000, bar_microns=100, end_error_pixels=0, bar_error_microns=1
    )
    assert calibration.relative_uncertainty == pytest.approx(0.01)
    reading_3_percent = 1000 * 0.03 / math.sqrt(2)
    both = Calibration.from_scale_bar(1000, 100, reading_3_percent, bar_error_microns=4)
    assert both.relative_uncertainty == pytest.approx(0.05)  # 3% and 4% make 5%, like 3-4-5


def test_from_two_clicked_points():
    calibration = Calibration.from_points((10, 10), (40, 50), microns=100)  # 30-40-50 triangle
    assert calibration.microns_per_pixel == 2.0


def test_uncertainty_of_a_length():
    calibration = Calibration(0.5, relative_uncertainty=0.02)
    assert calibration.length_uncertainty(40.0) == pytest.approx(0.8)


@pytest.mark.parametrize(
    "make",
    [
        lambda: Calibration(0),
        lambda: Calibration(-1),
        lambda: Calibration(float("nan")),
        lambda: Calibration(1, relative_uncertainty=-0.1),
        lambda: Calibration.from_scale_bar(0, 100),
        lambda: Calibration.from_points((5, 5), (5, 5), microns=10),
    ],
)
def test_nonsense_is_refused(make):
    with pytest.raises(ValueError):
        make()
