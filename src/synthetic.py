"""Synthetic particle image generator for reproducible testing and demos."""

from typing import List, Tuple

import cv2
import numpy as np


def generate_synthetic_particles(
    width: int = 640,
    height: int = 480,
    radii: Tuple[int, ...] = (12, 18, 24, 30, 16, 22, 28, 14),
    dark_on_light: bool = False,
    noise_std: float = 0.0,
    seed: int = 42,
) -> Tuple[np.ndarray, List[Tuple[int, int, int]]]:
    """Create a synthetic grayscale image with non-overlapping circles.

    Returns:
        (image, placed_circles) where each circle is (cx, cy, radius).
    """
    rng = np.random.default_rng(seed)
    bg_val = 230 if dark_on_light else 20
    fg_val = 40 if dark_on_light else 230

    canvas = np.full((height, width), bg_val, dtype=np.uint8)
    placed: List[Tuple[int, int, int]] = []

    for r in radii:
        margin = r + 10
        for _ in range(200):
            cx = int(rng.integers(margin, width - margin))
            cy = int(rng.integers(margin, height - margin))
            # Keep circles well separated so Week 1 contour baseline counts each individually.
            if all((cx - px) ** 2 + (cy - py) ** 2 >= (r + pr + 12) ** 2 for px, py, pr in placed):
                cv2.circle(canvas, (cx, cy), r, int(fg_val), thickness=-1)
                placed.append((cx, cy, r))
                break

    if noise_std > 0:
        noise = rng.normal(0.0, noise_std, size=canvas.shape)
        canvas = np.clip(canvas.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR), placed

