import math

import numpy as np
import pytest

from particle_analyzer.evaluation import Score, compare_labels


def row(*numbers):
    """A label image that is only one pixel high."""
    return np.array([numbers], dtype=np.int32)


def test_a_perfect_answer():
    truth = row(1, 1, 0, 2, 2)
    assert compare_labels(truth, truth) == Score(2, 2, [0, 0])


def test_the_numbers_themselves_do_not_matter():
    score = compare_labels(row(7, 7, 0, 3, 3), row(1, 1, 0, 4, 4))
    assert score == Score(2, 2, [0, 0])  # and unused numbers are not counted as particles


def test_two_particles_merged_into_one_lower_the_recall():
    score = compare_labels(row(1, 1, 1, 1), row(1, 1, 2, 2))  # exactly half is not enough
    assert (score.true_count, score.found_count, score.recall) == (2, 1, 0)


def test_one_particle_cut_into_pieces_lowers_the_precision():
    score = compare_labels(row(1, 1, 1, 2), row(1, 1, 1, 1))
    assert (score.recall, score.precision) == (1, 0.5)
    assert score.diameter_errors == pytest.approx([math.sqrt(3 / 4) - 1])


def test_a_particle_where_nothing_is():
    score = compare_labels(row(1, 1, 0, 2), row(1, 1, 0, 0))
    assert (score.recall, score.precision) == (1, 0.5)


def test_size_error_is_positive_when_measured_too_large():
    (error,) = compare_labels(row(1, 1, 1, 1), row(1, 1, 1, 0)).diameter_errors
    assert error == pytest.approx(math.sqrt(4 / 3) - 1)


def test_empty_images():
    nothing = row(0, 0)
    assert compare_labels(nothing, nothing) == Score(0, 0, [])
    assert compare_labels(nothing, nothing).recall == 1
    missed = compare_labels(nothing, row(1, 1))
    assert (missed.recall, missed.precision) == (0, 1)  # found nothing, so nothing false either
    assert compare_labels(row(1, 1), nothing).precision == 0


def test_scores_of_several_images_add_up():
    total = Score(10, 8, [0.1] * 6) + Score(10, 12, [0.2] * 9)
    assert (total.recall, total.precision) == (0.75, 0.75)


def test_images_of_different_size_are_refused():
    with pytest.raises(ValueError, match="same size"):
        compare_labels(row(1, 1), row(1))


def test_f1_needs_both_recall_and_precision():
    assert Score(10, 10, [0.0] * 5).f1 == 0.5
    assert Score(10, 30, [0.0] * 10).f1 == 0.5  # everything found, but two thirds is nonsense
    assert Score(0, 0, []).f1 == 1


# --- Leaving particles out ------------------------------------------------------------------------


def square(labels, number, left, size, top=5):
    labels[top : top + size, left : left + size] = number


def picture(*squares):
    """A 30 x 60 label image. Each square is (number, left, size)."""
    labels = np.zeros((30, 60), dtype=np.int32)
    for number, left, size in squares:
        square(labels, number, left, size)
    return labels


def test_a_small_particle_is_neither_missed_nor_a_mistake():
    truth = picture((1, 5, 12), (2, 30, 4))
    large_only = picture((1, 5, 12))
    assert compare_labels(large_only, truth, min_diameter=10) == Score(1, 1, [0])
    assert compare_labels(truth, truth, min_diameter=10) == Score(1, 1, [0])


def test_a_small_thing_where_nothing_is_does_not_count_but_a_large_one_does():
    truth = picture((1, 5, 12))
    assert compare_labels(picture((1, 5, 12), (2, 30, 4)), truth, min_diameter=10).precision == 1
    assert compare_labels(picture((1, 5, 12), (2, 30, 14)), truth, min_diameter=10).precision == 0.5


def test_the_true_size_decides_when_the_two_sizes_are_on_either_side_of_the_limit():
    larger, smaller = picture((1, 5, 10)), picture((1, 5, 9))  # diameters 11.3 and 10.2
    found_too_small = compare_labels(smaller, larger, min_diameter=11)
    assert (found_too_small.true_count, found_too_small.found_count) == (1, 1)
    assert found_too_small.diameter_errors == pytest.approx([-0.1])
    assert compare_labels(larger, smaller, min_diameter=11) == Score(0, 0, [])


@pytest.mark.parametrize("turns", range(4))
def test_particles_cut_off_by_any_edge_are_left_out(turns):
    truth = picture((1, 0, 12), (2, 30, 12))  # the first one touches the left edge
    truth = np.rot90(truth, turns)
    assert compare_labels(truth, truth) == Score(2, 2, [0, 0])
    assert compare_labels(truth, truth, skip_cut_off=True) == Score(1, 1, [0])
