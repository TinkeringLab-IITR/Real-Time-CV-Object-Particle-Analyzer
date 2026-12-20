"""Measure every particle in a label image. All lengths are in pixels.

scripts/compare_formulas.py shows how the formulas used here were chosen.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class Measurement:
    """What we know about one particle."""

    label: int  # its number in the label image
    x: float  # centre
    y: float
    area: float
    aspect_ratio: float  # length / width: 1 for a circle or a square, more if it is stretched
    circularity: float  # 1 for a circle, 0.79 for a square, near 0 for a needle

    @property
    def diameter(self) -> float:
        """Equivalent circular diameter: the circle that has the same area as this particle."""
        return 2 * math.sqrt(self.area / math.pi)

    @property
    def length(self) -> float:
        """Long axis of the ellipse with the same area and aspect ratio as this particle."""
        return self.diameter * math.sqrt(self.aspect_ratio)

    @property
    def width(self) -> float:
        """Short axis of that ellipse."""
        return self.diameter / math.sqrt(self.aspect_ratio)


def measure_particles(labels: np.ndarray, include_cut_off: bool = False) -> list[Measurement]:
    """Measure each particle, in the order of their numbers.

    Particles cut off by the edge of the image are left out: the part we can see says nothing about
    the size of the whole.
    """
    height, width = labels.shape
    measurements = []
    # find_objects gives the box around each label, so that every particle is measured in its own
    # small piece of the image. A number that is not used gives None.
    for label, box in enumerate(ndimage.find_objects(labels), start=1):
        if box is None:
            continue
        rows, columns = box
        is_cut_off = (
            rows.start == 0 or columns.start == 0 or rows.stop == height or columns.stop == width
        )
        if include_cut_off or not is_cut_off:
            shape = labels[box] == label
            measurements.append(_measure(shape, label, left=columns.start, top=rows.start))
    return measurements


def _measure(shape: np.ndarray, label: int, left: int, top: int) -> Measurement:
    """`shape` is True inside the particle. Its top left corner is at (left, top) in the image."""
    rows, columns = np.nonzero(shape)
    area = rows.size  # simply the number of pixels
    return Measurement(
        label=label,
        x=left + float(columns.mean()),
        y=top + float(rows.mean()),
        area=area,
        aspect_ratio=_aspect_ratio(rows, columns),
        # 4 * pi * area / perimeter^2 is exactly 1 for a circle and less for anything else. Tiny
        # particles can come out just above 1, because a few pixels can't draw a round outline.
        circularity=min(1.0, 4 * math.pi * area / _perimeter(shape) ** 2),
    )


def _aspect_ratio(rows: np.ndarray, columns: np.ndarray) -> float:
    """Length divided by width, from how far the pixels are spread out in each direction."""
    # The covariance matrix holds the spread along x, along y, and how the two go together. Its
    # eigenvalues are the spread along the particle's own long and short axis, however it is turned.
    covariance = np.cov(np.stack([columns, rows]), bias=True)
    # A pixel is a small square, not a point, and 1/12 is the spread inside one. Without it, a
    # particle one pixel wide would have no width at all.
    short, long = np.linalg.eigvalsh(covariance) + 1 / 12
    return math.sqrt(long / short)  # the spread is a variance, so it grows with length squared


def _perimeter(shape: np.ndarray) -> float:
    """Length of the outline, by counting how often straight lines cross it (Crofton's formula).

    Walking along the outline from pixel to pixel gives a staircase, which is longer than the real
    curve. Instead, lay parallel lines over the particle: the longer its outline, the more often
    they cross it. This is done in four directions: across, down and along both diagonals.
    """
    padded = np.pad(shape, 1)  # so that the outline never lies on the edge of the array
    across = np.count_nonzero(padded[:, 1:] != padded[:, :-1])
    down = np.count_nonzero(padded[1:, :] != padded[:-1, :])
    diagonal = np.count_nonzero(padded[1:, 1:] != padded[:-1, :-1])
    other_diagonal = np.count_nonzero(padded[1:, :-1] != padded[:-1, 1:])
    # Neighbouring diagonal lines are only 1/sqrt(2) pixels apart, so each crossing counts less.
    crossings = across + down + (diagonal + other_diagonal) / math.sqrt(2)
    return float(math.pi / 8 * crossings)
