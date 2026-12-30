"""Draw a fake metal powder image so we can test without a real dataset.

We choose the circle sizes ourselves, so we know the right answer
and can check whether count_particles.py gets it.
"""
from pathlib import Path

import cv2
import numpy as np

SIZE = 800          # image width and height in pixels
N_PARTICLES = 40    # how many particles to draw
OUT = Path("samples/synthetic_powder.png")

rng = np.random.default_rng(seed=42)   # fixed seed = same image every time
image = np.full((SIZE, SIZE), 40, dtype=np.uint8)   # dark grey background

placed = []   # (x, y, radius) of every particle drawn so far
while len(placed) < N_PARTICLES:
    r = int(rng.integers(12, 40))
    x, y = (int(v) for v in rng.integers(r + 5, SIZE - r - 5, size=2))
    # keep a gap of 6 px so particles do not touch (touching ones come later)
    if all(np.hypot(x - px, y - py) > r + pr + 6 for px, py, pr in placed):
        cv2.circle(image, (x, y), r, int(rng.integers(150, 220)), thickness=-1)
        placed.append((x, y, r))

# add camera-like noise
noise = rng.normal(0, 10, image.shape)
image = np.clip(image + noise, 0, 255).astype(np.uint8)

OUT.parent.mkdir(exist_ok=True)
cv2.imwrite(str(OUT), image)

mean_diameter = np.mean([2 * r for _, _, r in placed])
print(f"Saved {OUT}")
print(f"True count: {len(placed)}, true mean diameter: {mean_diameter:.1f} px")
