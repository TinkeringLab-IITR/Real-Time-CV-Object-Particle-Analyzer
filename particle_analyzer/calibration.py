"""Turn lengths in pixels into lengths in microns (µm), and say how sure we are of the scale.

A microscope image has no units. To get them, photograph something of known length (the scale bar
burnt into the image, or a stage micrometer: a glass slide with lines exactly 10 µm apart) and count
how many pixels it covers. That gives the scale, in µm per pixel.

Reading the bar is never perfect, so the scale has an uncertainty. It is a *systematic* error:
every particle in the image is made larger or smaller by the same factor. Measuring more particles
does not make it smaller.
"""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Calibration:
    microns_per_pixel: float
    relative_uncertainty: float = 0.0  # 0.01 means the scale may be about 1% off

    def __post_init__(self) -> None:
        if not self.microns_per_pixel > 0:
            raise ValueError("The scale must be a positive number of µm per pixel")
        if not self.relative_uncertainty >= 0:
            raise ValueError("The uncertainty can't be negative")

    @classmethod
    def from_scale_bar(
        cls,
        bar_pixels: float,
        bar_microns: float,
        end_error_pixels: float = 1.0,
        bar_error_microns: float = 0.0,
    ) -> "Calibration":
        """Scale from a bar of known length that is `bar_pixels` long in the image.

        `end_error_pixels`: how far off each end of the bar may be read. The ends are blurred, so
        one pixel is honest; with a sharp bar and a zoomed-in view, 0.5 is possible.
        `bar_error_microns`: how far off the bar itself may be (a stage micrometer comes with a
        certificate that says so). 0 if the bar is taken as exact.
        """
        if not (bar_pixels > 0 and bar_microns > 0):
            raise ValueError("The bar must have a positive length in pixels and in µm")
        # Two ends, each read independently, so their errors add like the sides of a right
        # triangle: sqrt(e² + e²) = e·√2. The same holds for the reading and the bar itself.
        reading = math.sqrt(2) * end_error_pixels / bar_pixels
        bar = bar_error_microns / bar_microns
        return cls(bar_microns / bar_pixels, math.hypot(reading, bar))

    @classmethod
    def from_points(
        cls,
        start: tuple[float, float],
        end: tuple[float, float],
        microns: float,
        end_error_pixels: float = 1.0,
    ) -> "Calibration":
        """Scale from the two ends of a scale bar, for example where the user clicked."""
        bar_pixels = math.dist(start, end)
        return cls.from_scale_bar(bar_pixels, microns, end_error_pixels)

    def length(self, pixels: float | np.ndarray) -> float | np.ndarray:
        """A length (or an array of them) in µm. Works for diameters, lengths and widths alike."""
        return _scale(pixels, self.microns_per_pixel)

    def area(self, pixels: float | np.ndarray) -> float | np.ndarray:
        """An area (or an array of them) in µm². A pixel is a square with sides of the scale."""
        return _scale(pixels, self.microns_per_pixel**2)

    def length_uncertainty(self, microns: float) -> float:
        """How far off a length in µm may be because of the scale alone."""
        return abs(microns) * self.relative_uncertainty


def _scale(values: float | np.ndarray, factor: float) -> float | np.ndarray:
    """Multiply, and give back a plain float for a single number and an array for an array."""
    scaled = np.asarray(values, dtype=float) * factor
    return float(scaled) if scaled.ndim == 0 else scaled
