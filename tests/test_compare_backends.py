import numpy as np
import pytest

from scripts.compare_backends import Result, add_photo, counted_diameters, typical


def squares(*sizes):
    """Squares next to each other, not touching each other or the edge of the image."""
    labels = np.zeros((40, 200), dtype=np.int32)
    left = 2
    for number, size in enumerate(sizes, start=1):
        labels[2 : 2 + size, left : left + size] = number
        left += size + 2
    return labels


def test_counted_diameters_leaves_out_small_particles():
    diameters = counted_diameters(squares(20, 5, 10), min_diameter=8)
    assert diameters == pytest.approx([20 * 2 / np.sqrt(np.pi), 10 * 2 / np.sqrt(np.pi)])


def test_count_and_d50_errors_of_one_photo():
    result = Result()
    add_photo(result, squares(22, 22, 22), squares(20, 20), min_diameter=5, seconds=0.5)
    assert result.count_errors == pytest.approx([0.5])  # 3 instead of 2
    assert result.d50_errors == pytest.approx([0.1])
    assert result.seconds == [0.5]


def test_a_photo_where_nothing_is_found_has_a_count_error_but_no_d50():
    result = Result()
    add_photo(result, squares(), squares(20, 20), min_diameter=5, seconds=0.5)
    assert result.count_errors == [-1]
    assert result.d50_errors == []


def test_a_photo_without_particles_only_counts_for_the_score():
    result = Result()
    add_photo(result, squares(20), squares(), min_diameter=5, seconds=0.5)
    assert result.count_errors == []
    assert result.score.found_count == 1


def test_results_do_not_share_their_lists():
    first, second = Result(), Result()
    add_photo(first, squares(20), squares(20), min_diameter=5, seconds=0.5)
    assert second.score.true_count == 0 and second.seconds == []


def test_typical_ignores_the_sign():
    assert typical([-0.3, 0.1, 0.2]) == "20.0%"
    assert typical([]) == "-"
