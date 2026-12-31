"""One interface for every way of finding particles.

A backend takes a photo and returns a label image: 0 is background, 1 is the first particle, 2 the
second, and so on. Everything after that (measuring, calibration, statistics, scoring) only sees the
label image, so the app can offer a choice of backends without any other code changing.

There are two: `ClassicalBackend` here, and `YoloBackend` in yolo.py. `segment_photo` runs either of
them on a photo of any size.
"""

from typing import Protocol

import cv2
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


# Particles are looked for in a copy with at most this many pixels on the longer side. A phone photo
# has 4000 and more. That takes ten times as long and a lot of memory, and hardly changes the sizes
# (scripts/measure_speed.py).
WORKING_SIZE = 2048


def working_scale(shape: tuple[int, ...]) -> float:
    """How much smaller that copy is: 0.5 means half as wide and half as high, 1 the same size."""
    return min(1.0, WORKING_SIZE / max(shape[:2]))


def segment_photo(backend: Backend, image: np.ndarray) -> np.ndarray:
    """Like backend.segment(image), but fast and with little memory for large photos too.

    The label image has the size of the original photo again. So all measurements, and the scale in
    µm per pixel, are about the pixels of the photo that somebody uploaded.
    """
    scale = working_scale(image.shape)
    if scale == 1:
        return backend.segment(image)
    height, width = image.shape[:2]
    small_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    # AREA averages all the pixels that become one. That also takes away some of the noise.
    labels = backend.segment(cv2.resize(image, small_size, interpolation=cv2.INTER_AREA))
    # NEAREST only copies. Averaging labels 1 and 3 would give 2, which is another particle.
    return cv2.resize(labels, (width, height), interpolation=cv2.INTER_NEAREST)


# What the app offers. The last one was chosen by scripts/tune_classical.py on 102 SEM photos.
CLASSICAL_PRESETS = {
    "Find out automatically": ClassicalBackend(),
    "Dark particles, bright background": ClassicalBackend(PreprocessSettings(dark_particles=True)),
    "Bright particles, dark background": ClassicalBackend(PreprocessSettings(dark_particles=False)),
    "Powder in an electron microscope (SEM)": ClassicalBackend(
        PreprocessSettings(dark_particles=False, flatten=False, denoise_size=9), neck_ratio=0.7
    ),
}
