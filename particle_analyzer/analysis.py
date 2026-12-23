"""Decide which of the found particles count, and measure those."""

from dataclasses import dataclass

import numpy as np

from particle_analyzer.measurement import Measurement, measure_particles


@dataclass(frozen=True)
class Analysis:
    labels: np.ndarray  # the label image everything below was measured on
    particles: list[Measurement]  # the ones that count
    cut_off_count: int  # touching the edge of the photo, so their full size is unknown
    too_small_count: int  # below the smallest size asked for: probably dust or noise

    @property
    def diameters(self) -> np.ndarray:
        """Equivalent circular diameters in pixels."""
        return np.array([particle.diameter for particle in self.particles])


def analyze(labels: np.ndarray, min_diameter: float = 0) -> Analysis:
    """Measure a label image. `min_diameter` is in pixels."""
    whole = measure_particles(labels)
    counted = [particle for particle in whole if particle.diameter >= min_diameter]
    found_count = np.count_nonzero(np.unique(labels))  # different numbers, without background's 0
    return Analysis(
        labels=labels,
        particles=counted,
        cut_off_count=found_count - len(whole),
        too_small_count=len(whole) - len(counted),
    )
