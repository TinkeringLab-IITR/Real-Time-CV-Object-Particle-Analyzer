"""One interface for every way of finding particles.

A backend takes a photo and returns a label image: 0 is background, 1 is the first particle, 2 the
second, and so on. Everything after that (measuring, calibration, statistics, scoring) only sees the
label image, so the app can offer a choice of backends without any other code changing.

There are two: `ClassicalBackend` here, and `YoloBackend` in yolo.py.
"""

from typing import Protocol

import numpy as np

from particle_analyzer.preprocessing import PreprocessSettings, make_mask
from particle_analyzer.segmentation import NECK_RATIO, split_touching


class Backend(Protocol):
    """Anything with a name and this `segment` method is a backend. It doesn't have to inherit."""

    name: str

    def segment(self, image: np.ndarray) -> np.ndarray:
        """`image` may be grey or colour (BGR), 8 or 16 bit. Returns a label image of its size."""
        ...


class ClassicalBackend:
    """Threshold, then watershed: Days 3 and 5. Needs no training and no extra packages."""

    name = "Classical"

    def __init__(self, settings: PreprocessSettings | None = None, neck_ratio: float = NECK_RATIO):
        self.settings = settings or PreprocessSettings()
        self.neck_ratio = neck_ratio

    def segment(self, image: np.ndarray) -> np.ndarray:
        return split_touching(make_mask(image, self.settings), self.neck_ratio)


# What the app offers. The last one was chosen by scripts/tune_classical.py on 102 SEM photos.
CLASSICAL_PRESETS = {
    "Find out automatically": ClassicalBackend(),
    "Dark particles, bright background": ClassicalBackend(PreprocessSettings(dark_particles=True)),
    "Bright particles, dark background": ClassicalBackend(PreprocessSettings(dark_particles=False)),
    "Powder in an electron microscope (SEM)": ClassicalBackend(
        PreprocessSettings(dark_particles=False, flatten=False, denoise_size=9), neck_ratio=0.7
    ),
}
