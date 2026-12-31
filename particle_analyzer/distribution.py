"""Particle size distribution (PSD): from a list of diameters to D10, D50, D90, span, histogram.

Every function takes the diameters in whatever unit they are in (pixels or µm) and gives its answer
in the same unit.

Two ways to weigh the particles:

- **number**: every particle counts once. D50 is the size that half of the *particles* are below.
- **volume**: every particle counts by its volume, d³ (for a sphere π/6 · d³; the π/6 cancels).
  D50 is the size that half of the *material* is below. Laser diffraction, the usual lab
  instrument, reports this one, so it is the one to compare with.

The same powder gives very different numbers: a few large particles hardly change the number
distribution, but they can hold most of the volume.
"""

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

Weighting = Literal["number", "volume"]

FEW_PARTICLES = 30  # with fewer, D10 and D90 rest on two or three particles

# With fewer, the ± of the volume D90 is too small (scripts/validate_sizes.py). A few large
# particles decide it, and the bootstrap can't know about large ones that were never photographed.
ENOUGH_FOR_VOLUME_D90 = 1000
VOLUME_D90_NOTE = (
    f"With fewer than {ENOUGH_FOR_VOLUME_D90:,} particles, the volume D90 is less certain than its "
    "± says, because a few large particles decide it."
)


def particle_weights(diameters: np.ndarray, weighting: Weighting = "number") -> np.ndarray:
    """How much each particle counts."""
    if weighting == "number":
        return np.ones_like(diameters, dtype=float)
    if weighting == "volume":
        return np.asarray(diameters, dtype=float) ** 3
    raise ValueError(f"weighting must be 'number' or 'volume', not {weighting!r}")


def percentile(diameters, percent: float, weighting: Weighting = "number") -> float:
    """The size below which `percent` % of the particles (or of the volume) lie. D50 is percent=50.

    Sort the particles and stack their weights up from 0 to 100%. Each particle covers a step of
    that stack, and we say it sits in the *middle* of its step. Between particles we draw a straight
    line. With equal weights this is the "Hazen" percentile, (i - ½) / n, and it treats the
    smallest and the largest particle the same way.
    """
    sizes = _checked(diameters)
    order = np.argsort(sizes)
    sizes = sizes[order]
    weights = particle_weights(sizes, weighting)
    stacked = np.cumsum(weights)
    middles = 100 * (stacked - weights / 2) / stacked[-1]
    # np.interp gives the first or last size for a percent outside the middles: we can't say
    # anything below the smallest particle we saw, or above the largest.
    return float(np.interp(percent, middles, sizes))


@dataclass(frozen=True)
class SizeSummary:
    count: int
    weighting: Weighting
    d10: float
    d50: float
    d90: float
    mean: float  # number: plain average, D[1,0]. Volume: Σd⁴ / Σd³, the De Brouckere mean D[4,3]

    @property
    def span(self) -> float:
        """Width of the distribution compared with its middle: (D90 - D10) / D50. No unit.

        Because it is a ratio, a wrong scale changes every size by the same factor and leaves the
        span exactly as it was.
        """
        return (self.d90 - self.d10) / self.d50


def summarize(diameters, weighting: Weighting = "number") -> SizeSummary:
    sizes = _checked(diameters)
    return SizeSummary(
        count=sizes.size,
        weighting=weighting,
        d10=percentile(sizes, 10, weighting),
        d50=percentile(sizes, 50, weighting),
        d90=percentile(sizes, 90, weighting),
        mean=float(np.average(sizes, weights=particle_weights(sizes, weighting))),
    )


@dataclass(frozen=True)
class Histogram:
    edges: np.ndarray  # bin borders, one more than there are bins
    percent: np.ndarray  # share of all particles (or of all volume) in each bin

    @property
    def cumulative(self) -> np.ndarray:
        """Percent at or below the upper edge of each bin."""
        return np.cumsum(self.percent)


def histogram(
    diameters,
    bins: int | np.ndarray = 20,
    weighting: Weighting = "number",
    log_bins: bool = True,
) -> Histogram:
    """Share of the particles (or volume) in each size bin.

    `bins` is a number of bins between the smallest and the largest particle, or the edges
    themselves, to put two samples on the same bins. Particles outside given edges still count
    in the total, so the bars then add up to less than 100% and the missing part is visible.

    Log bins grow by the same *factor* each time (10, 12.6, 15.8, 20 ...). Particle sizes spread
    over factors, not steps, so a log-normal powder gives a symmetric bell, and the small
    particles are not all squeezed into the first bin. ISO 9276-1 plots it this way too.
    """
    sizes = _checked(diameters)
    if isinstance(bins, int):
        smallest, largest = sizes.min(), sizes.max()
        if smallest == largest:  # all the same size: make a bin around it
            smallest, largest = smallest * 0.9, largest * 1.1
        spacing = np.geomspace if log_bins else np.linspace
        edges = spacing(smallest, largest, bins + 1)
    else:
        edges = np.asarray(bins, dtype=float)
    weights = particle_weights(sizes, weighting)
    in_bins, _ = np.histogram(sizes, edges, weights=weights)
    return Histogram(edges, 100 * in_bins / weights.sum())


def cumulative_curve(diameters, weighting: Weighting = "number") -> tuple[np.ndarray, np.ndarray]:
    """The sorted sizes, and for each the percent of particles (or volume) at or below it.

    This is the staircase that D10, D50 and D90 are read from.
    """
    sizes = np.sort(_checked(diameters))
    stacked = np.cumsum(particle_weights(sizes, weighting))
    return sizes, 100 * stacked / stacked[-1]


@dataclass(frozen=True)
class Uncertainty:
    """How far off a D value may be (one standard deviation), and why."""

    sampling: float  # we measured some particles, not all of them in the powder
    scale: float  # the calibration may be off

    @property
    def total(self) -> float:
        """The two causes are independent, so they add like the sides of a right triangle."""
        return math.hypot(self.sampling, self.scale)


def percentile_uncertainty(
    diameters,
    percent: float,
    weighting: Weighting = "number",
    scale_uncertainty: float = 0.0,
    resamples: int = 500,
    seed: int = 0,
) -> Uncertainty:
    """Uncertainty of one D value, for example D50.

    Sampling, by the **bootstrap**: draw n particles from our own n particles at random, with
    repeats allowed, and work out the D value again. Do that 500 times. The spread of the answers
    shows how much the result depends on *which* particles we happened to measure. It needs no
    formula and works for every weighting.

    Scale: `scale_uncertainty` is the relative uncertainty of the calibration
    (`Calibration.relative_uncertainty`). It moves every size by the same factor, so the D value
    moves by that factor too.
    """
    sizes = _checked(diameters)
    rng = np.random.default_rng(seed)
    # One draw at a time. All 500 in one table would take 200 MB for the particles of a long video.
    again = [
        percentile(sizes[rng.integers(0, sizes.size, size=sizes.size)], percent, weighting)
        for _ in range(resamples)
    ]
    value = percentile(sizes, percent, weighting)
    # Particles of one single size always give the same answer. np.std would then return a rounding
    # error like 0.0000000000000036 instead of 0.
    spread = 0.0 if np.ptp(again) <= 1e-9 * value else float(np.std(again))
    return Uncertainty(sampling=spread, scale=value * scale_uncertainty)


def _checked(diameters) -> np.ndarray:
    sizes = np.asarray(diameters, dtype=float).ravel()
    if sizes.size == 0:
        raise ValueError("There are no particles to describe")
    if not np.all(np.isfinite(sizes) & (sizes > 0)):
        raise ValueError("Every diameter must be a positive number")
    return sizes
