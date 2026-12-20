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
    def precision(self) -> float:
        """Which part of the found particles is real? Cutting one into pieces lowers this."""
        return len(self.diameter_errors) / self.found_count if self.found_count else 1.0

    def __add__(self, other: "Score") -> "Score":
        """The score of several images together."""
        return Score(
            self.true_count + other.true_count,
            self.found_count + other.found_count,
            self.diameter_errors + other.diameter_errors,
        )


def compare_labels(found: np.ndarray, truth: np.ndarray) -> Score:
    """Compare two label images of the same size.

    A found particle is correct if it overlaps a true one by more than half: pixels in both,
    divided by pixels in either (IoU). More than half means that it can only fit one true
    particle, so nothing is counted twice.
    """
    if found.shape != truth.shape:
        raise ValueError("The two label images must have the same size")
    # shared[t, f] is the number of pixels that belong to true particle t and found particle f.
    shape = (int(truth.max()) + 1, int(found.max()) + 1)
    pairs = np.ravel_multi_index((truth.ravel(), found.ravel()), shape)
    shared = np.bincount(pairs, minlength=shape[0] * shape[1]).reshape(shape)
    true_areas, found_areas = shared.sum(axis=1), shared.sum(axis=0)

    errors = []
    for t, f in np.argwhere(shared > 0):
        either = true_areas[t] + found_areas[f] - shared[t, f]
        if t > 0 and f > 0 and shared[t, f] / either > 0.5:  # number 0 is background
            errors.append(math.sqrt(found_areas[f] / true_areas[t]) - 1)
    return Score(np.count_nonzero(true_areas[1:]), np.count_nonzero(found_areas[1:]), errors)
