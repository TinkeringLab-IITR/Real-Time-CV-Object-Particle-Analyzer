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


def _make_studio_background(width: int, height: int, rng: np.random.Generator) -> np.ndarray:
    y_grad = np.linspace(246, 224, height, dtype=np.float32)[:, None]
    x_grad = np.linspace(4, -6, width, dtype=np.float32)[None, :]
    surface = np.clip(y_grad + x_grad, 0, 255)
    noise = rng.normal(0.0, 2.0, size=(height, width))
    base = np.clip(surface + noise, 0, 255).astype(np.uint8)
    return cv2.merge([base, base, base])


def generate_touching_scene(
    width: int = 640,
    height: int = 480,
    seed: int = 7,
) -> Tuple[np.ndarray, int]:
    """
    Generate a studio scene containing both isolated particles and touching clusters
    (2 touching pairs + 1 touching triple + 3 isolated = 10 total particles).

    Naive external contour detection merges the touching clusters into 6 blobs,
    while Distance Transform + Watershed separates all 10 individual particles.
    """
    rng = np.random.default_rng(seed)
    img = _make_studio_background(width, height, rng)

    # (cx, cy, radius, shade) — carefully placed so touching pairs/chain overlap by ~6-8 px
    particles = [
        # Touching Pair 1 (top-left)
        (132, 165, 36, 42),
        (196, 178, 34, 56),
        # Touching Triple Chain (center-right)
        (392, 185, 34, 48),
        (454, 170, 33, 62),
        (512, 200, 34, 40),
        # Touching Pair 2 (bottom-left)
        (160, 355, 34, 52),
        (220, 368, 32, 38),
        # 3 Isolated particles of varied sizes
        (308, 125, 22, 50),
        (332, 332, 28, 44),
        (525, 358, 30, 58),
    ]

    for cx, cy, r, shade in particles:
        body = (shade, shade + 4, shade + 10)
        rim = (min(255, shade + 26), min(255, shade + 28), min(255, shade + 32))
        cv2.circle(img, (cx, cy), r, body, -1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), max(4, r - 4), rim, 1, cv2.LINE_AA)

    # Add a few tiny dust specks
    for _ in range(8):
        sx = int(rng.integers(12, width - 12))
        sy = int(rng.integers(60, height - 12))
        img[sy : sy + 2, sx : sx + 2] = (45, 45, 45)

    return img, len(particles)


class SyntheticParticleStream:
    """
    Deterministic frame generator of smoothly moving particles for camera-free
    real-time tracking benchmarks and demos.
    """

    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        count: int = 6,
        num_frames: int = 45,
        seed: int = 11,
    ) -> None:
        self.width = width
        self.height = height
        self.num_frames = num_frames
        self.frame_idx = 0
        self.is_image = False

        rng = np.random.default_rng(seed)
        self._bg = _make_studio_background(width, height, rng)

        # Initialize well-spaced particles with smooth non-colliding lane velocities
        self._particles: List[List[float]] = []
        base_specs = [
            (95.0, 125.0, 3.2, 0.9, 26.0, 44.0),
            (535.0, 130.0, -3.0, 1.1, 30.0, 54.0),
            (110.0, 255.0, 2.8, -0.7, 24.0, 38.0),
            (525.0, 270.0, -2.6, 0.8, 28.0, 50.0),
            (130.0, 395.0, 3.1, -0.9, 25.0, 46.0),
            (500.0, 400.0, -2.9, -0.8, 22.0, 58.0),
        ]
        for spec in base_specs[:count]:
            self._particles.append(list(spec))

    def read(self) -> Tuple[bool, np.ndarray]:
        if self.num_frames > 0 and self.frame_idx >= self.num_frames:
            return False, None  # type: ignore[return-value]

        frame = self._bg.copy()
        top_bound = 66.0
        pad = 16.0

        for p in self._particles:
            cx, cy, vx, vy, r, shade = p
            cx += vx
            cy += vy
            if cx - r < pad or cx + r > self.width - pad:
                vx = -vx
                cx = float(np.clip(cx, pad + r, self.width - pad - r))
            if cy - r < top_bound or cy + r > self.height - pad:
                vy = -vy
                cy = float(np.clip(cy, top_bound + r, self.height - pad - r))
            p[0], p[1], p[2], p[3] = cx, cy, vx, vy

            s = int(shade)
            cv2.circle(frame, (int(round(cx)), int(round(cy))), int(round(r)), (s, s + 4, s + 10), -1, cv2.LINE_AA)
            cv2.circle(
                frame,
                (int(round(cx)), int(round(cy))),
                max(4, int(round(r)) - 4),
                (min(255, s + 26), min(255, s + 28), min(255, s + 32)),
                1,
                cv2.LINE_AA,
            )

        self.frame_idx += 1
        return True, frame

    def release(self) -> None:
        pass
