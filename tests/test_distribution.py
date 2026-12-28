import math
import tracemalloc

import numpy as np
import pytest

from particle_analyzer.calibration import Calibration
from particle_analyzer.distribution import (
    cumulative_curve,
    histogram,
    percentile,
    percentile_uncertainty,
    summarize,
)
from particle_analyzer.measurement import measure_particles
from particle_analyzer.preprocessing import make_mask
from particle_analyzer.segmentation import split_touching
from particle_analyzer.synthetic import SyntheticSettings, make_image


def test_number_percentiles_are_the_hazen_percentiles():
    sizes = np.random.default_rng(0).lognormal(3, 0.4, 101)
    for percent in (10, 50, 90):
        expected = np.percentile(sizes, percent, method="hazen")
        assert percentile(sizes, percent) == pytest.approx(expected)


def test_small_example_by_hand():
    # Four particles: each covers 25% of the stack, and sits in the middle of its step,
    # at 12.5%, 37.5%, 62.5% and 87.5%. 50% lies half-way between the 2nd and the 3rd.
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([4, 1, 3, 2], 12.5) == 1  # the order of the list does not matter
    assert percentile([1, 2, 3, 4], 5) == 1  # below the smallest we saw: the smallest


def test_volume_weighting_by_hand():
    # A particle of size 2 has 8 times the volume of a particle of size 1.
    # Volume stack: 1/9 and 8/9, middles at 5.6% and 55.6%, so D50 is close to 2.
    d50 = percentile([1, 2], 50, "volume")
    assert d50 == pytest.approx(1 + (50 - 100 / 18) / (100 * 0.5))
    assert percentile([1, 2], 50, "number") == 1.5


def test_one_large_particle_moves_the_volume_d50_much_more_than_the_number_d50():
    sizes = [10] * 99 + [100]  # the large one holds 1000 / (99 + 1000) = 91% of the volume
    assert summarize(sizes, "number").d50 == 10
    assert summarize(sizes, "volume").d50 == pytest.approx(100, rel=0.5)


def test_log_normal_theory_hatch_choate():
    # For log-normal sizes with median m and spread s (of ln d), the volume median is
    # m · exp(3 s²). This is the Hatch-Choate relation: a check that does not use our code.
    median, spread = 30.0, 0.3
    sizes = np.random.default_rng(1).lognormal(math.log(median), spread, 200_000)
    assert percentile(sizes, 50) == pytest.approx(median, rel=0.01)
    assert percentile(sizes, 50, "volume") == pytest.approx(
        median * math.exp(3 * spread**2), rel=0.01
    )
    # And D10, D90 lie 1.2816 standard deviations from the median, on the log scale.
    assert percentile(sizes, 90) == pytest.approx(median * math.exp(1.2816 * spread), rel=0.01)


def test_summary_and_span():
    summary = summarize([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    assert summary.count == 10
    assert (summary.d10, summary.d50, summary.d90) == (1.5, 5.5, 9.5)
    assert summary.span == pytest.approx(8 / 5.5)
    assert summary.mean == 5.5


def test_volume_mean_is_d43():
    sizes = np.array([1.0, 2.0, 3.0])
    assert summarize(sizes, "volume").mean == pytest.approx(np.sum(sizes**4) / np.sum(sizes**3))


def test_a_wrong_scale_changes_every_d_value_but_not_the_span():
    sizes = np.random.default_rng(2).lognormal(3, 0.5, 300)
    right = summarize(Calibration(0.5).length(sizes), "volume")
    wrong = summarize(Calibration(0.55).length(sizes), "volume")
    assert wrong.d50 == pytest.approx(right.d50 * 1.1)
    assert wrong.span == pytest.approx(right.span)


def test_histogram_adds_up_to_100_percent():
    sizes = np.random.default_rng(3).lognormal(3, 0.5, 500)
    for weighting in ("number", "volume"):
        result = histogram(sizes, bins=15, weighting=weighting)
        assert len(result.edges) == 16
        assert result.percent.sum() == pytest.approx(100)
        assert result.cumulative[-1] == pytest.approx(100)


def test_log_bins_grow_by_the_same_factor():
    edges = histogram([1, 1000], bins=3).edges
    assert edges == pytest.approx([1, 10, 100, 1000])
    assert histogram([1, 1000], bins=3, log_bins=False).edges == pytest.approx([1, 334, 667, 1000])


def test_a_log_normal_sample_looks_symmetric_in_log_bins():
    sizes = np.random.default_rng(4).lognormal(3, 0.4, 20_000)
    edges = np.exp(3 + 0.4 * np.arange(-3, 3.5, 0.5))  # symmetric around the median on a log scale
    bars = histogram(sizes, bins=edges).percent
    assert bars == pytest.approx(bars[::-1], abs=0.6)


def test_particles_outside_given_edges_still_count_in_the_total():
    result = histogram([1, 2, 3, 50], bins=np.array([0.5, 5]))
    assert result.percent == pytest.approx([75])


def test_all_particles_the_same_size():
    result = histogram([20, 20, 20])
    assert result.percent.sum() == pytest.approx(100)
    assert result.edges[0] < 20 < result.edges[-1]


def test_cumulative_curve_is_a_staircase_to_100():
    sizes, percent = cumulative_curve([3, 1, 2, 2])
    assert sizes == pytest.approx([1, 2, 2, 3])
    assert percent == pytest.approx([25, 50, 75, 100])
    _, volume = cumulative_curve([1, 2], "volume")
    assert volume == pytest.approx([100 / 9, 100])


def test_bootstrap_uncertainty_shrinks_with_more_particles():
    rng = np.random.default_rng(5)
    few = percentile_uncertainty(rng.lognormal(3, 0.4, 50), 50)
    many = percentile_uncertainty(rng.lognormal(3, 0.4, 5000), 50)
    # Sampling error falls like 1 / sqrt(n): 100 times more particles, 10 times smaller.
    assert many.sampling < few.sampling / 5


def test_bootstrap_agrees_with_the_formula_for_the_median():
    # For a large sample the standard error of the median is sqrt(pi / 2) · sigma / sqrt(n)
    # for normal data. The bootstrap knows no formula, so this checks it.
    sizes = np.random.default_rng(6).normal(100, 10, 2000)
    expected = math.sqrt(math.pi / 2) * 10 / math.sqrt(2000)
    assert percentile_uncertainty(sizes, 50).sampling == pytest.approx(expected, rel=0.15)


def test_volume_d_values_are_less_certain_than_number_d_values():
    sizes = np.random.default_rng(7).lognormal(3, 0.6, 300)
    number = percentile_uncertainty(sizes, 50, "number")
    volume = percentile_uncertainty(sizes, 50, "volume")
    relative_number = number.sampling / percentile(sizes, 50, "number")
    relative_volume = volume.sampling / percentile(sizes, 50, "volume")
    assert relative_volume > relative_number  # a few large particles decide the volume D50


def test_scale_uncertainty_and_total():
    sizes = [10.0] * 20  # all equal, so the bootstrap finds no sampling error at all
    result = percentile_uncertainty(sizes, 50, scale_uncertainty=0.03)
    assert result.sampling == 0
    assert result.scale == pytest.approx(0.3)
    assert result.total == pytest.approx(0.3)


def test_particles_of_one_size_have_a_spread_of_exactly_zero():
    sizes = np.full(12, 31.022)
    assert np.std(np.full(500, 31.022)) != 0  # the rounding error that once reached the page
    assert percentile_uncertainty(sizes, 50).total == 0


def test_the_same_seed_gives_the_same_uncertainty():
    sizes = np.random.default_rng(8).lognormal(3, 0.4, 100)
    assert percentile_uncertainty(sizes, 90, seed=1) == percentile_uncertainty(sizes, 90, seed=1)


@pytest.mark.parametrize("bad", [[], [1, 0], [1, -2], [1, float("nan")]])
def test_nonsense_is_refused(bad):
    with pytest.raises(ValueError):
        summarize(bad)


def test_unknown_weighting_is_refused():
    with pytest.raises(ValueError, match="weighting"):
        percentile([1, 2], 50, "mass")


def test_whole_pipeline_from_image_to_microns():
    scene = SyntheticSettings(particle_count=60, size_spread=0.35, min_gap=0)
    result = make_image(scene, seed=3)
    found = [m.diameter for m in measure_particles(split_touching(make_mask(result.image)))]
    calibration = Calibration.from_scale_bar(bar_pixels=200, bar_microns=100)  # 0.5 µm per pixel

    truth = summarize(calibration.length(np.array([p.diameter for p in result.particles])))
    measured = summarize(calibration.length(np.array(found)))
    assert measured.count == truth.count
    for name in ("d10", "d50", "d90"):
        assert getattr(measured, name) == pytest.approx(getattr(truth, name), rel=0.02)


def test_uncertainty_of_a_long_video_needs_little_memory():
    sizes = np.random.default_rng(0).lognormal(3, 0.4, 20_000)
    tracemalloc.start()
    percentile_uncertainty(sizes, 50, resamples=100)
    _, most = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert most < 5_000_000  # bytes. All draws in one table would be 16 million
