"""Draw the outlines of the found particles over the photo, to check them by eye."""

import cv2
import numpy as np

from particle_analyzer.analysis import Analysis
from particle_analyzer.backends import working_scale

# Red, green, blue. Blue and orange stay different for people who can't tell red from green.
MEASURED_COLOR = (37, 125, 224)
LEFT_OUT_COLOR = (244, 114, 48)


def draw_overlay(gray: np.ndarray, analysis: Analysis) -> np.ndarray:
    """An RGB picture: measured particles get blue outlines, the ones left out orange ones.

    A large photo gives a smaller picture. A screen can't show more, and it saves a lot of memory.
    """
    labels = analysis.labels
    scale = working_scale(gray.shape)
    if scale < 1:
        size = (max(1, round(gray.shape[1] * scale)), max(1, round(gray.shape[0] * scale)))
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        labels = cv2.resize(labels, size, interpolation=cv2.INTER_NEAREST)
    # One colour per label number, so that `colors[labels]` colours the whole photo at once.
    colors = np.full((int(analysis.labels.max()) + 1, 3), LEFT_OUT_COLOR, dtype=np.uint8)
    colors[[particle.label for particle in analysis.particles]] = MEASURED_COLOR

    # About 2 pixels in a photo of 1000, and thicker in larger ones, which are shown shrunken.
    line = outlines(labels, thickness=max(1, round(max(gray.shape) / 500)))
    picture = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    picture[line] = colors[labels[line]]
    return picture


def outlines(labels: np.ndarray, thickness: int) -> np.ndarray:
    """True for particle pixels within `thickness` of something else: background or a neighbour.

    The line is drawn on the inside, so two particles that touch still get one line each.
    """
    # The largest and smallest number in the square around each pixel. Deep inside a particle both
    # are its own number. OpenCV can't do this with int32; float32 is exact up to 16 million.
    numbers = labels.astype(np.float32)
    square = np.ones((2 * thickness + 1, 2 * thickness + 1), dtype=np.uint8)
    same = cv2.dilate(numbers, square) == cv2.erode(numbers, square)
    return (labels > 0) & ~same
