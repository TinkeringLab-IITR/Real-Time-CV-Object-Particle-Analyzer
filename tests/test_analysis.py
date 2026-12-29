import numpy as np
import pytest

from particle_analyzer.analysis import analyze, size_warnings


def squares(side, inside, cut_off):
    """`inside` squares in the middle of the photo, and `cut_off` ones on its upper edge."""
    labels = np.zeros((3 * side, (side + 2) * max(inside, cut_off, 1) + 2), dtype=np.int32)
    for row, count, first in ((side + 1, inside, 1), (0, cut_off, 100)):
        for number in range(count):
            left = 2 + number * (side + 2)
            labels[row : row + side, left : left + side] = first + number
    return analyze(labels)


def test_large_whole_particles_give_no_warning():
    assert size_warnings(squares(20, inside=3, cut_off=3)) == []


def test_no_particles_give_no_warning():
    assert size_warnings(squares(20, inside=0, cut_off=0)) == []


def test_small_particles_give_a_warning():
    [warning] = size_warnings(squares(6, inside=3, cut_off=0))
    assert "less than 10 pixels" in warning


def test_what_counts_is_the_size_in_the_shrunken_photo():
    analysis = squares(20, inside=3, cut_off=0)  # 22.6 pixels, but only 9 after shrinking to 40%
    [warning] = size_warnings(analysis, scale=0.4)
    assert "less than 10 pixels" in warning


def test_a_particle_as_large_as_the_view_gives_a_warning():
    labels = np.zeros((100, 100), dtype=np.int32)
    labels[20:69, 20:70] = 1  # 24.5% of the photo
    assert size_warnings(analyze(labels)) == []
    labels[20:71, 20:70] = 1  # 25.5%
    [warning] = size_warnings(analyze(labels))
    assert "more than a quarter" in warning


@pytest.mark.parametrize("inside", [0, 2])
def test_mostly_cut_off_particles_give_a_warning(inside):
    [warning] = size_warnings(squares(20, inside=inside, cut_off=3))
    assert "cut off by the edge" in warning
