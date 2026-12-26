"""Which particles count, and what the picture shows about it."""

import numpy as np

from particle_analyzer.analysis import analyze
from particle_analyzer.backends import WORKING_SIZE
from particle_analyzer.overlay import LEFT_OUT_COLOR, MEASURED_COLOR, draw_overlay, outlines


def three_kinds():
    """Particle 1 counts, 2 is cut off by the left edge, 4 is tiny. Number 3 is not used."""
    labels = np.zeros((40, 40), dtype=np.int32)
    labels[5:15, 10:20] = 1
    labels[20:30, 0:8] = 2
    labels[32:34, 30:32] = 4
    return labels


def test_every_found_particle_is_counted_exactly_once():
    analysis = analyze(three_kinds(), min_diameter=5)
    assert [particle.label for particle in analysis.particles] == [1]
    assert (analysis.cut_off_count, analysis.too_small_count) == (1, 1)
    assert analysis.diameters.tolist() == [analysis.particles[0].diameter]


def test_no_smallest_size_keeps_everything_that_is_whole():
    analysis = analyze(three_kinds())
    assert [particle.label for particle in analysis.particles] == [1, 4]
    assert analysis.too_small_count == 0


def test_empty_photo():
    analysis = analyze(np.zeros((40, 40), dtype=np.int32))
    assert (analysis.particles, analysis.cut_off_count, analysis.too_small_count) == ([], 0, 0)
    gray = np.full((40, 40), 90, dtype=np.uint8)
    assert np.all(draw_overlay(gray, analysis) == 90)  # nothing drawn, nothing broken


def test_colour_says_whether_a_particle_was_measured():
    gray = np.full((40, 40), 90, dtype=np.uint8)
    picture = draw_overlay(gray, analyze(three_kinds(), min_diameter=5))
    assert tuple(picture[5, 12]) == MEASURED_COLOR
    assert tuple(picture[20, 3]) == LEFT_OUT_COLOR  # cut off
    assert tuple(picture[32, 30]) == LEFT_OUT_COLOR  # too small
    assert tuple(picture[10, 15]) == (90, 90, 90)  # the inside stays visible
    assert tuple(picture[2, 2]) == (90, 90, 90)  # and so does the background
    assert np.all(gray == 90)  # the photo itself isn't painted on


def test_touching_particles_each_get_their_own_line():
    labels = np.zeros((20, 30), dtype=np.int32)
    labels[5:15, 5:15] = 1
    labels[5:15, 15:25] = 2
    line = outlines(labels, thickness=1)
    assert line[10].nonzero()[0].tolist() == [5, 14, 15, 24]
    assert not line[labels == 0].any()


def test_thickness():
    labels = np.zeros((30, 30), dtype=np.int32)
    labels[5:25, 5:25] = 1
    assert outlines(labels, thickness=3)[15].nonzero()[0].tolist() == [5, 6, 7, 22, 23, 24]


def test_a_large_photo_gives_a_smaller_picture_with_the_same_outlines():
    labels = np.zeros((1000, 2 * WORKING_SIZE), dtype=np.int32)
    labels[200:600, 200:600] = 1
    picture = draw_overlay(np.zeros(labels.shape, dtype=np.uint8), analyze(labels))
    assert picture.shape == (500, WORKING_SIZE, 3)
    assert tuple(picture[101, 200]) == MEASURED_COLOR  # on the upper edge of the square
    assert tuple(picture[200, 200]) == (0, 0, 0)  # in its middle
