"""Compare found particles with the true ones: how many were found, and how wrong are the sizes?"""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Score:
    true_count: int
    found_count: int
    diameter_errors: list[float]  # one per correct particle. +0.02 means measured 2% too large

    @property
    def recall(self) -> float:
        """Which part of the true particles was found? Merging two into one lowers this."""
        return len(self.diameter_errors) / self.true_count if self.true_count else 1.0

    @property
    def correct_count(self) -> int:
        return len(self.diameter_errors)

    @property
    def precision(self) -> float:
        """Which part of the found particles is real? Cutting one into pieces lowers this."""
        return len(self.diameter_errors) / self.found_count if self.found_count else 1.0

    @property
    def f1(self) -> float:
        """Recall and precision in one number. It is only high if both are."""
        both_counts = self.true_count + self.found_count
        return 2 * self.correct_count / both_counts if both_counts else 1.0

    def __add__(self, other: "Score") -> "Score":
        """The score of several images together."""
        return Score(
            self.true_count + other.true_count,
            self.found_count + other.found_count,
            self.diameter_errors + other.diameter_errors,
        )


def compare_labels(
    found: np.ndarray, truth: np.ndarray, min_diameter: float = 0, skip_cut_off: bool = False
) -> Score:
    """Compare two label images of the same size.

    A found particle is correct if it overlaps a true one by more than half: pixels in both,
    divided by pixels in either (IoU). More than half means that it can only fit one true
    particle, so nothing is counted twice.

    `min_diameter` (in pixels) and `skip_cut_off` leave out particles that are too small, or cut
    off by the edge of the image. Such a true particle is not expected to be found. Finding it is
    not a mistake either, so whatever was found in its place is left out as well.
    """
    if found.shape != truth.shape:
        raise ValueError("The two label images must have the same size")
    # shared[t, f] is the number of pixels that belong to true particle t and found particle f.
    shape = (int(truth.max()) + 1, int(found.max()) + 1)
    pairs = np.ravel_multi_index((truth.ravel(), found.ravel()), shape)
    shared = np.bincount(pairs, minlength=shape[0] * shape[1]).reshape(shape)
    true_areas, found_areas = shared.sum(axis=1), shared.sum(axis=0)

    true_counts = _which_count(truth, true_areas, min_diameter, skip_cut_off)
    found_counts = _which_count(found, found_areas, min_diameter, skip_cut_off)
    errors = []
    for t, f in np.argwhere(shared > 0):
        either = true_areas[t] + found_areas[f] - shared[t, f]
        if t > 0 and f > 0 and shared[t, f] / either > 0.5:  # number 0 is background
            # They are the same particle, so the true one decides for both. Otherwise a true
            # particle of 15 pixels that was measured as 14 would be neither found nor missed.
            found_counts[f] = true_counts[t]
            if true_counts[t]:
                errors.append(math.sqrt(found_areas[f] / true_areas[t]) - 1)
    return Score(np.count_nonzero(true_counts), np.count_nonzero(found_counts), errors)


def _which_count(
    labels: np.ndarray, areas: np.ndarray, min_diameter: float, skip_cut_off: bool
) -> np.ndarray:
    """For each number in the label image: does that particle count? Number 0 never does."""
    counts = (areas > 0) & (2 * np.sqrt(areas / math.pi) >= min_diameter)
    counts[0] = False
    if skip_cut_off:
        for edge in (labels[0], labels[-1], labels[:, 0], labels[:, -1]):
            counts[np.unique(edge)] = False
    return counts
