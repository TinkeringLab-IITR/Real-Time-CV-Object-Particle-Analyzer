import math

import numpy as np
import pytest

from particle_analyzer.measurement import measure_particles
from particle_analyzer.preprocessing import make_mask
from particle_analyzer.segmentation import label_blobs
from particle_analyzer.synthetic import SyntheticSettings, make_image


def picture(*rows):
    """A tiny label image, drawn with digits. A dot is background."""
    return np.array([[0 if c == "." else int(c) for c in row] for row in rows], dtype=np.int32)


def measure_rectangle(length, width, angle_deg):
    """Draw one rectangle at any angle and measure it."""
    rows, columns = np.indices((120, 120)) - 60.2  # not exactly on a pixel, as in real life
    angle = math.radians(angle_deg)
    along = columns * math.cos(angle) + rows * math.sin(angle)
    across = rows * math.cos(angle) - columns * math.sin(angle)
    inside = (np.abs(along) <= length / 2) & (np.abs(across) <= width / 2)
    (measurement,) = measure_particles(inside.astype(np.int32))
    return measurement


# --- Against known shapes -------------------------------------------------------------------------


@pytest.mark.parametrize("max_aspect_ratio", [1, 1.5, 3])
def test_particles_drawn_by_formula_get_their_true_size_and_shape(max_aspect_ratio):
    settings = SyntheticSettings(particle_count=20, max_aspect_ratio=max_aspect_ratio)
    truth = make_image(settings, seed=4)
    measurements = measure_particles(truth.labels)
    assert [m.label for m in measurements] == list(range(1, 21))
    for found, true in zip(measurements, truth.particles, strict=True):
        assert found.x == pytest.approx(true.x, abs=0.2)
        assert found.y == pytest.approx(true.y, abs=0.2)
        assert found.diameter == pytest.approx(true.diameter, rel=0.015)
        assert found.length == pytest.approx(true.length, abs=0.5)
        assert found.width == pytest.approx(true.width, abs=0.5)


@pytest.mark.parametrize("diameter", [10, 20, 40, 100])
def test_circles_have_circularity_1(diameter):
    settings = SyntheticSettings(
        particle_count=5, median_diameter=diameter, size_spread=0, max_aspect_ratio=1
    )
    for found in measure_particles(make_image(settings).labels):
        assert 0.96 <= found.circularity <= 1
        assert found.aspect_ratio == pytest.approx(1, abs=0.05)


@pytest.mark.parametrize("angle_deg", [0, 20, 45, 77, 90])
@pytest.mark.parametrize("length, width", [(40, 40), (60, 30), (80, 20)])
def test_rectangles_at_any_angle(length, width, angle_deg):
    found = measure_rectangle(length, width, angle_deg)
    assert found.area == pytest.approx(length * width, rel=0.04)
    assert found.aspect_ratio == pytest.approx(length / width, rel=0.04)
    true_circularity = 4 * math.pi * length * width / (2 * (length + width)) ** 2
    # A flat side along one of the four directions is seen about 5% too short, so the circularity
    # comes out up to 13% too high. At angles in between it is closer.
    assert found.circularity == pytest.approx(true_circularity, rel=0.14)


def test_a_dent_lowers_the_circularity_but_hardly_the_diameter():
    rows, columns = np.indices((100, 100)) - 50
    disc = rows**2 + columns**2 <= 30**2
    bitten = disc & ((rows**2 + (columns - 30) ** 2) > 12**2)
    (whole,) = measure_particles(disc.astype(np.int32))
    (dented,) = measure_particles(bitten.astype(np.int32))
    assert dented.circularity < 0.9 * whole.circularity
    assert dented.diameter > 0.95 * whole.diameter


# --- Tiny pictures that can be checked by hand ----------------------------------------------------


def test_numbers_of_a_small_block():
    (found,) = measure_particles(
        picture(
            ".....",
            ".11..",
            ".11..",
            ".....",
        )
    )
    assert (found.label, found.x, found.y, found.area) == (1, 1.5, 1.5, 4)
    assert found.diameter == pytest.approx(2 * math.sqrt(4 / math.pi))
    assert found.aspect_ratio == pytest.approx(1)


def test_length_times_width_gives_the_area_back():
    found = measure_rectangle(60, 20, 30)
    assert math.pi / 4 * found.length * found.width == pytest.approx(found.area)


def test_a_line_one_pixel_wide_is_four_times_as_long_as_wide():
    (found,) = measure_particles(picture("......", ".1111.", "......"))
    assert found.aspect_ratio == pytest.approx(4)


def test_single_pixel_does_not_crash():
    (found,) = measure_particles(picture("...", ".1.", "..."))
    assert found.area == 1 and found.aspect_ratio == 1 and found.circularity <= 1


def test_touching_neighbours_are_measured_separately():
    first, second = measure_particles(
        picture(
            "......",
            ".1122.",
            ".1122.",
            ".1122.",
            "......",
        )
    )
    assert first.area == second.area == 6
    assert second.x == first.x + 2
    assert first.circularity == second.circularity


def test_a_neighbour_inside_the_same_box_is_not_counted():
    first, second = measure_particles(
        picture(
            "......",
            ".1112.",
            ".1222.",
            ".1222.",
            "......",
        )
    )
    assert (first.area, second.area) == (5, 7)


def test_missing_numbers_are_skipped():
    labels = picture(".....", ".2.5.", ".....")
    assert [m.label for m in measure_particles(labels)] == [2, 5]


def test_no_particles_gives_an_empty_list():
    assert measure_particles(np.zeros((5, 5), np.int32)) == []


# --- The edge of the image ------------------------------------------------------------------------


def test_particles_touching_any_of_the_four_edges_are_left_out():
    labels = picture(
        "..1....",
        ".......",
        "2..5..3",
        ".......",
        "....4..",
    )
    assert [m.label for m in measure_particles(labels)] == [5]
    everything = measure_particles(labels, include_cut_off=True)
    assert [m.label for m in everything] == [1, 2, 3, 4, 5]


def test_leaving_out_cut_off_particles_keeps_the_sizes_right():
    # All particles are the same size, so any other size is a particle we see only half of.
    settings = SyntheticSettings(median_diameter=40, size_spread=0, max_aspect_ratio=1)
    labels = make_image(settings).labels[60:-60, 60:-60]
    kept = [m.diameter for m in measure_particles(labels)]
    everything = [m.diameter for m in measure_particles(labels, include_cut_off=True)]
    assert len(kept) >= 5
    assert kept == pytest.approx([40] * len(kept), rel=0.01)
    assert min(everything) < 35


# --- From photo to sizes --------------------------------------------------------------------------


def test_label_blobs_numbers_each_white_area():
    mask = picture("1.1", "...", "11.").astype(np.uint8) * 255
    labels = label_blobs(mask)
    assert labels.max() == 3
    assert np.array_equal(labels > 0, mask > 0)
    assert labels[2, 0] == labels[2, 1]


@pytest.mark.parametrize("scene", [{}, {"noise": 15}, {"uneven_light": 0.5}], ids=str)
def test_sizes_measured_in_a_photo_match_the_truth(scene):
    truth = make_image(SyntheticSettings(**scene), seed=2)
    measurements = measure_particles(label_blobs(make_mask(truth.image)))
    assert len(measurements) == len(truth.particles)
    for true in truth.particles:
        found = min(measurements, key=lambda m: math.hypot(m.x - true.x, m.y - true.y))
        assert math.hypot(found.x - true.x, found.y - true.y) < 1
        assert found.diameter == pytest.approx(true.diameter, rel=0.04)
        assert found.aspect_ratio == pytest.approx(true.length / true.width, rel=0.08)
