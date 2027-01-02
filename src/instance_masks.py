from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class InstanceMask:
    x: int
    y: int
    pixels: np.ndarray

    def __post_init__(self):
        mask = np.asarray(self.pixels, dtype=bool)
        if mask.ndim != 2 or not mask.any():
            raise ValueError("An instance must have a nonempty two-dimensional mask")
        if self.x < 0 or self.y < 0:
            raise ValueError("Instance coordinates must be nonnegative")
        mask = mask.copy()
        mask.setflags(write=False)
        object.__setattr__(self, "pixels", mask)

    @classmethod
    def from_mask(cls, mask, x=0, y=0):
        mask = np.asarray(mask, dtype=bool)
        if mask.ndim != 2 or not mask.any():
            raise ValueError("An instance must have a nonempty two-dimensional mask")
        rows, cols = np.nonzero(mask)
        top, bottom = int(rows.min()), int(rows.max()) + 1
        left, right = int(cols.min()), int(cols.max()) + 1
        return cls(x + left, y + top, mask[top:bottom, left:right])

    @property
    def area(self):
        return int(np.count_nonzero(self.pixels))

    @property
    def diameter(self):
        return math.sqrt(4 * self.area / math.pi)

    @property
    def centroid(self):
        rows, cols = np.nonzero(self.pixels)
        return float(self.x + cols.mean()), float(self.y + rows.mean())

    @property
    def bounds(self):
        h, w = self.pixels.shape
        return self.x, self.y, w, h

    def slices(self, image_shape):
        x, y, w, h = self.bounds
        if y + h > image_shape[0] or x + w > image_shape[1]:
            raise ValueError("Instance mask lies outside image bounds")
        return slice(y, y + h), slice(x, x + w)

    def to_full_mask(self, image_shape):
        result = np.zeros(image_shape[:2], dtype=bool)
        result[self.slices(image_shape)] = self.pixels
        return result
