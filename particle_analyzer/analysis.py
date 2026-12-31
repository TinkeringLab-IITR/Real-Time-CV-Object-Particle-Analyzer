"""Decide which of the found particles count, and measure those."""

from dataclasses import dataclass

import numpy as np

from particle_analyzer.measurement import Measurement, measure_particles

# Below this, one pixel more or less at the edge changes the size a lot. In scripts/stress_test.py,
# particles of 8 pixels came out 6% too small.
FEW_PIXELS = 10

# A "particle" that covers more of the photo than this is probably the background or a frame.
HUGE_PART = 0.25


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


def size_warnings(analysis: Analysis, scale: float = 1.0) -> list[str]:
    """Reasons not to trust the sizes, in words for the app. Usually there are none.

    `scale` is how much the photo was shrunk to look for particles (see backends.working_scale).
    """
    measured = len(analysis.particles)
    warnings = []
    if measured and np.median(analysis.diameters) * scale < FEW_PIXELS:
        warnings.append(
            f"Most particles are less than {FEW_PIXELS} pixels wide, too few to measure them well. "
            "Take the photo with more magnification, or crop it to a smaller part."
        )
    if any(particle.area > HUGE_PART * analysis.labels.size for particle in analysis.particles):
        warnings.append(
            "One particle covers more than a quarter of the photo. That is probably the "
            "background, inside a dark frame or the round view of an eyepiece. Look at the "
            "outlines. Crop the photo, or choose dark or bright particles in the left panel."
        )
    if analysis.cut_off_count > measured:
        warnings.append(
            "More particles are cut off by the edge than were measured. Large ones are cut off "
            "more often, so the sizes come out too small. Take the photo with less magnification."
        )
    return warnings
