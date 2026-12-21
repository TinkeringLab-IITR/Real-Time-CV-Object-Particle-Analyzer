"""Synthetic particle scene generator for reproducible, camera-free demos and tests."""

from typing import List, Tuple
import cv2
import numpy as np


def generate_synthetic_scene(
    width: int = 640,
    height: int = 480,
    count: int = 9,
    seed: int = 42,
) -> Tuple[np.ndarray, int]:
    """
    Generate a realistic test image containing non-overlapping dark circular and
    elliptical particles on a softly shaded light background, plus tiny noise specks.

    Returns (bgr_image, placed_particle_count).
    """
    rng = np.random.default_rng(seed)

    # Softly shaded light studio surface + gentle sensor noise
    y_grad = np.linspace(246, 224, height, dtype=np.float32)[:, None]
    x_grad = np.linspace(4, -6, width, dtype=np.float32)[None, :]
    surface = np.clip(y_grad + x_grad, 0, 255)
    noise = rng.normal(0.0, 2.5, size=(height, width))
    base = np.clip(surface + noise, 0, 255).astype(np.uint8)
    img = cv2.merge([base, base, base])

    placed: List[Tuple[int, int, int]] = []
    margin = 48
    top_margin = 76
    attempts = 0
    max_attempts = count * 80

    while len(placed) < count and attempts < max_attempts:
        attempts += 1
        rx = int(rng.integers(18, 42))
        # Mix mostly circular particles with a few slightly elliptical ones
        ry = rx if rng.random() < 0.6 else max(14, int(rx * rng.uniform(0.72, 1.0)))
        bound = max(rx, ry)
        cx = int(rng.integers(margin + bound, width - margin - bound))
        cy = int(rng.integers(top_margin + bound, height - margin - bound))

        # Keep particles cleanly separated with breathing room
        if any(np.hypot(cx - px, cy - py) < (bound + pr + 18) for px, py, pr in placed):
            continue

        angle = float(rng.uniform(0, 180))
        shade = int(rng.integers(32, 72))
        body_color = (shade, shade + 4, shade + 10)
        rim_color = (min(255, shade + 28), min(255, shade + 30), min(255, shade + 34))

        cv2.ellipse(img, (cx, cy), (rx, ry), angle, 0, 360, body_color, -1, cv2.LINE_AA)
        cv2.ellipse(
            img,
            (cx, cy),
            (max(4, rx - 4), max(4, ry - 4)),
            angle,
            0,
            360,
            rim_color,
            1,
            cv2.LINE_AA,
        )
        placed.append((cx, cy, bound))

    # Add a few tiny 2x2 dust specks that morphological cleanup + area filter should remove
    for _ in range(10):
        sx = int(rng.integers(10, width - 10))
        sy = int(rng.integers(10, height - 10))
        img[sy : sy + 2, sx : sx + 2] = (45, 45, 45)

    return img, len(placed)
