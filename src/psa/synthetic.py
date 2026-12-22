"""Synthetic particle images with known ground truth.

Real images never tell you the "true" particle sizes. A synthetic image does:
we choose every diameter ourselves, draw the particles, and save the answer
key next to the image. Later stages are tested by checking that the measured
sizes match this answer key.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Particle:
    id: int
    x: float           # centre column, pixels
    y: float           # centre row, pixels
    diameter_px: float # true diameter we asked for
    area_px: int       # pixels actually painted (the discrete "true" area)


def make_circles_image(
    height: int = 512,
    width: int = 512,
    n_particles: int = 60,
    mean_diameter: float = 24.0,
    sigma: float = 0.35,
    min_diameter: float = 6.0,
    min_gap: float = 3.0,
    background: float = 0.15,
    foreground: float = 0.85,
    noise_std: float = 0.03,
    blur_sigma: float = 1.0,
    bit_depth: int = 8,
    seed: int | None = 0,
) -> tuple[np.ndarray, list[Particle]]:
    """Draw non-overlapping bright discs on a dark background.

    Diameters follow a log-normal distribution (typical for real powders):
    the median diameter is ``mean_diameter`` and ``sigma`` is the spread of
    log(diameter). Discs never touch (``min_gap`` pixels apart), so a perfect
    segmentation recovers every particle exactly.

    Returns the image (uint8 or uint16, shape (H, W)) and the list of
    particles actually placed. Fewer than ``n_particles`` may fit.
    """
    if bit_depth not in (8, 16):
        raise ValueError("bit_depth must be 8 or 16")
    rng = np.random.default_rng(seed)

    diameters = rng.lognormal(mean=np.log(mean_diameter), sigma=sigma, size=n_particles)
    diameters = np.clip(diameters, min_diameter, min(height, width) / 4)
    diameters = np.sort(diameters)[::-1]  # place big ones first, they are harder to fit

    canvas = np.zeros((height, width), dtype=np.float32)
    label = np.zeros((height, width), dtype=np.int32)
    yy, xx = np.mgrid[0:height, 0:width]
    placed: list[tuple[float, float, float]] = []
    particles: list[Particle] = []

    for d in diameters:
        r = d / 2
        for _attempt in range(500):
            x = rng.uniform(r + 1, width - r - 1)   # keep fully inside the frame
            y = rng.uniform(r + 1, height - r - 1)
            if all((x - px) ** 2 + (y - py) ** 2 >= (r + pr + min_gap) ** 2 for px, py, pr in placed):
                break
        else:
            continue  # no room left for this size
        mask = (xx - x) ** 2 + (yy - y) ** 2 <= r**2
        pid = len(particles) + 1
        label[mask] = pid
        canvas[mask] = 1.0
        placed.append((x, y, r))
        particles.append(Particle(pid, round(x, 2), round(y, 2), round(float(d), 3), int(mask.sum())))

    img = background + (foreground - background) * canvas
    if blur_sigma > 0:
        import cv2  # local import keeps this module importable without OpenCV
        img = cv2.GaussianBlur(img, (0, 0), blur_sigma)
    if noise_std > 0:
        img = img + rng.normal(0.0, noise_std, img.shape).astype(np.float32)
    img = np.clip(img, 0.0, 1.0)

    max_val = 255 if bit_depth == 8 else 65535
    dtype = np.uint8 if bit_depth == 8 else np.uint16
    return (img * max_val).round().astype(dtype), particles


def particles_to_csv(particles: list[Particle], path, um_per_px: float | None = None) -> None:
    """Write the ground-truth answer key as CSV."""
    import csv

    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        header = ["id", "x_px", "y_px", "diameter_px", "area_px"]
        if um_per_px:
            header.append("diameter_um")
        w.writerow(header)
        for p in particles:
            row = [p.id, p.x, p.y, p.diameter_px, p.area_px]
            if um_per_px:
                row.append(round(p.diameter_px * um_per_px, 3))
            w.writerow(row)
