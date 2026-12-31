import numpy as np
import pytest

from particle_analyzer.charts import bin_count, distribution_figure, size_text
from particle_analyzer.distribution import summarize

SIZES = np.random.default_rng(0).lognormal(np.log(30), 0.4, 200)


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (0.12345, "0.123"),
        (1.2345, "1.23"),
        (12.345, "12.3"),
        (123.45, "123"),
        (1234.5, "1,234"),
        (0, "0"),
    ],
)
def test_sizes_are_written_with_three_digits(value, text):
    assert size_text(value) == text


@pytest.mark.parametrize(
    ("value", "text"), [(9.996, "10.0"), (99.96, "100"), (999.7, "1,000"), (0.09999, "0.100")]
)
def test_rounding_up_to_a_new_digit_does_not_add_one(value, text):
    assert size_text(value) == text


def test_uncertainties_can_use_fewer_digits():
    assert [size_text(value, 2) for value in (0.6161, 1.26, 12.3)] == ["0.62", "1.3", "12"]


@pytest.mark.parametrize(("largest", "ticks"), [(50, "D1"), (500, "D2")])
def test_narrow_distributions_get_more_labels_on_the_axis(largest, ticks):
    assert (
        distribution_figure(np.array([10, 20, largest]), "number", "px").layout.xaxis.dtick == ticks
    )


@pytest.mark.parametrize(("particles", "bins"), [(1, 5), (100, 10), (400, 20), (5000, 25)])
def test_more_particles_give_finer_bins(particles, bins):
    assert bin_count(particles) == bins


@pytest.mark.parametrize("weighting", ["number", "volume"])
def test_figure_shows_the_same_numbers_as_the_statistics(weighting):
    bars, curve, d_values = distribution_figure(SIZES, weighting, "µm").data
    assert sum(bars.y) == pytest.approx(100)
    assert curve.y[-1] == pytest.approx(100)
    summary = summarize(SIZES, weighting)
    assert list(d_values.x) == [summary.d10, summary.d50, summary.d90]
    assert list(d_values.y) == [10, 50, 90]
    assert d_values.text[1].split() == ["D50", size_text(summary.d50), "µm"]


def test_bars_touch_and_cover_every_particle():
    bars = distribution_figure(SIZES, "number", "px").data[0]
    left, right = bars.x - bars.width / 2, bars.x + bars.width / 2
    assert np.allclose(left[1:], right[:-1])
    assert (left[0], right[-1]) == pytest.approx((SIZES.min(), SIZES.max()))


@pytest.mark.parametrize("sizes", [[12.0], [12.0, 12.0, 12.0]])
def test_one_size_only_still_gives_a_figure(sizes):
    bars = distribution_figure(np.array(sizes), "volume", "px").data[0]
    assert sum(bars.y) == pytest.approx(100)
