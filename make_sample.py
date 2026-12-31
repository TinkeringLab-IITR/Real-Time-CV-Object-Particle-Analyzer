"""Draw two fake metal powder images so we can test without a real dataset.

We choose the circle sizes ourselves, so we know the right answers
and can check whether count_particles.py gets them.

  samples/synthetic_powder.png   40 particles, none touching
  samples/touching_powder.png    40 particles, 15 pairs overlapping slightly
"""
from pathlib import Path

import cv2
import numpy as np

SIZE = 800    # image width and height in pixels
NOISE = 10    # how grainy the image is


def is_free(x, y, r, placed, gap=6):
    """True if this circle keeps a gap from every circle already placed."""
    return all(np.hypot(x - px, y - py) > r + pr + gap for px, py, pr in placed)


def place_separate(rng, count, placed):
    """Add circles that do not touch anything."""
    target = len(placed) + count
    while len(placed) < target:
        r = int(rng.integers(12, 40))
        x, y = (int(v) for v in rng.integers(r + 5, SIZE - r - 5, size=2))
        if is_free(x, y, r, placed):
            placed.append((x, y, r))


def place_pairs(rng, count, placed):
    """Add pairs of circles that overlap a little."""
    added = 0
    while added < count:
        r1, r2 = (int(v) for v in rng.integers(15, 38, size=2))
        x1, y1 = (int(v) for v in rng.integers(r1 + 5, SIZE - r1 - 5, size=2))
        # put the second centre slightly closer than "just touching"
        distance = r1 + r2 - 0.15 * min(r1, r2)
        angle = rng.uniform(0, 2 * np.pi)
        x2 = int(x1 + distance * np.cos(angle))
        y2 = int(y1 + distance * np.sin(angle))
        inside = r2 + 5 < x2 < SIZE - r2 - 5 and r2 + 5 < y2 < SIZE - r2 - 5
        if inside and is_free(x1, y1, r1, placed) and is_free(x2, y2, r2, placed):
            placed += [(x1, y1, r1), (x2, y2, r2)]
            added += 1


def save_image(rng, placed, path):
    """Draw the circles, add camera-like noise and save."""
    image = np.full((SIZE, SIZE), 40, dtype=np.uint8)   # dark grey background
    for x, y, r in placed:
        cv2.circle(image, (x, y), r, int(rng.integers(150, 220)), thickness=-1)
    noise = rng.normal(0, NOISE, image.shape)
    image = np.clip(image + noise, 0, 255).astype(np.uint8)
    path.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(path), image)
    mean_diameter = np.mean([2 * r for _, _, r in placed])
    print(f"Saved {path}")
    print(f"  True count: {len(placed)}, true mean diameter: {mean_diameter:.1f} px")


def main():
    rng = np.random.default_rng(seed=42)   # fixed seed = same images every time
    separate = []
    place_separate(rng, 40, separate)
    save_image(rng, separate, Path("samples/synthetic_powder.png"))

    rng = np.random.default_rng(seed=7)
    touching = []
    place_pairs(rng, 15, touching)
    place_separate(rng, 10, touching)
    save_image(rng, touching, Path("samples/touching_powder.png"))


if __name__ == "__main__":
    main()
