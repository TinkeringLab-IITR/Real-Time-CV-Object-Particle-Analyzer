"""Draw fake microscope images in which the size of every particle is known exactly.

A real photo can't tell us whether a measurement is right. These can, because we chose the sizes
ourselves: they are the "ground truth" that every later step is tested against.

All lengths are in pixels. Images are (height, width) arrays, and x runs right, y runs down.
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np

MAX_TRIES_PER_PARTICLE = 2000


@dataclass(frozen=True)
class Particle:
    """One ellipse. `length` and `width` are its full axes, not half of them."""

    x: float
    y: float
    length: float
    width: float
    angle_deg: float

    @property
    def area(self) -> float:
        return math.pi / 4 * self.length * self.width

    @property
    def diameter(self) -> float:
        """Equivalent circular diameter: the circle that has the same area as this particle."""
        return 2 * math.sqrt(self.area / math.pi)

    def outline(self, corners: int = 64) -> np.ndarray:
        """`corners` points around the edge, as (x, y) rows: a polygon like a hand-drawn label.

        A polygon with 64 corners has 0.16% less area than the ellipse around it.
        """
        t = np.linspace(0, 2 * math.pi, corners, endpoint=False)
        along, across = self.length / 2 * np.cos(t), self.width / 2 * np.sin(t)
        angle = math.radians(self.angle_deg)
        # The opposite of the turn in _draw_labels: from the ellipse's own axes back to x and y.
        x = self.x + along * math.cos(angle) - across * math.sin(angle)
        y = self.y + along * math.sin(angle) + across * math.cos(angle)
        return np.column_stack([x, y])


@dataclass(frozen=True)
class SyntheticSettings:
    image_width: int = 640
    image_height: int = 480
    particle_count: int = 40

    # Sizes follow a log-normal distribution, as real powders usually do. `size_spread` is the
    # standard deviation of ln(diameter): 0 makes every particle the same size.
    median_diameter: float = 30.0
    size_spread: float = 0.25
    max_aspect_ratio: float = 1.5  # longest possible length / width; 1 gives perfect circles

    # Smallest distance between two particles. 0 lets them touch, negative lets them overlap.
    min_gap: float = 4.0

    # Brightness, from 0 (black) to 255 (white).
    background: float = 200.0
    particle_brightness: float = 90.0

    # What a real microscope and camera do to the picture.
    blur: float = 1.0  # out-of-focus blur: standard deviation in pixels
    noise: float = 5.0  # camera noise: standard deviation in grey levels
    uneven_light: float = 0.0  # 0.5: the left edge gets only half of the light


@dataclass(frozen=True)
class SyntheticImage:
    image: np.ndarray  # what the camera sees: uint8 grey levels
    labels: np.ndarray  # the true answer: 0 is background, 1 is particles[0], 2 is particles[1]...
    particles: list[Particle]


def make_image(settings: SyntheticSettings | None = None, seed: int = 0) -> SyntheticImage:
    """Draw one image. The same settings and seed always give exactly the same image."""
    settings = settings or SyntheticSettings()
    rng = np.random.default_rng(seed)
    particles = _place_particles(settings, rng)
    labels = _draw_labels(particles, settings)
    return SyntheticImage(_photograph(labels, settings, rng), labels, particles)


def _place_particles(settings: SyntheticSettings, rng: np.random.Generator) -> list[Particle]:
    """Give every particle a random size and a random free place."""
    log_median = math.log(settings.median_diameter)
    diameters = rng.lognormal(log_median, settings.size_spread, settings.particle_count)

    placed: list[Particle] = []
    # Largest first, like packing a suitcase: small ones still fit in the gaps afterwards.
    for diameter in sorted(diameters, reverse=True):
        aspect_ratio = rng.uniform(1, settings.max_aspect_ratio)
        length = diameter * math.sqrt(aspect_ratio)  # stretch one way and squeeze the other,
        width = diameter / math.sqrt(aspect_ratio)  # so that the area stays the same
        angle_deg = rng.uniform(0, 180)
        x, y = _find_free_place(length / 2, placed, settings, rng)
        placed.append(Particle(x, y, length, width, angle_deg))
    return placed


def _find_free_place(
    radius: float, placed: list[Particle], settings: SyntheticSettings, rng: np.random.Generator
) -> tuple[float, float]:
    """Try random places until one is fully inside the image and far enough from the others."""
    margin = radius + 2  # keeps the blurred outline inside the image as well
    if 2 * margin < min(settings.image_width, settings.image_height):
        for _ in range(MAX_TRIES_PER_PARTICLE):
            x = rng.uniform(margin, settings.image_width - margin)
            y = rng.uniform(margin, settings.image_height - margin)
            # Every particle is treated as the circle around it. That is stricter than needed for
            # long ones, but simple, and it guarantees the gap.
            if all(
                math.hypot(x - other.x, y - other.y) >= radius + other.length / 2 + settings.min_gap
                for other in placed
            ):
                return x, y
    raise ValueError("The particles do not fit. Use fewer or smaller ones, or a larger image")


def _draw_labels(particles: list[Particle], settings: SyntheticSettings) -> np.ndarray:
    """Write each particle's number into every pixel whose centre lies inside its ellipse."""
    labels = np.zeros((settings.image_height, settings.image_width), dtype=np.int32)
    rows, columns = np.indices(labels.shape)
    for number, particle in enumerate(particles, start=1):
        angle = math.radians(particle.angle_deg)
        dx, dy = columns - particle.x, rows - particle.y
        # Turn the axes so that they line up with the ellipse: `along` its length, `across` it.
        along = dx * math.cos(angle) + dy * math.sin(angle)
        across = dy * math.cos(angle) - dx * math.sin(angle)
        inside = (2 * along / particle.length) ** 2 + (2 * across / particle.width) ** 2 <= 1
        labels[inside] = number
    return labels


def _photograph(
    labels: np.ndarray, settings: SyntheticSettings, rng: np.random.Generator
) -> np.ndarray:
    """Turn the perfect picture into a realistic one, in the order it happens in a microscope."""
    scene = np.where(labels > 0, settings.particle_brightness, settings.background)

    # 1. The lamp: light falls off towards the left edge.
    light = np.linspace(1 - settings.uneven_light, 1, settings.image_width)
    scene = scene * light

    # 2. The lens: blur. OpenCV works out the kernel size from sigma when it is given (0, 0).
    if settings.blur > 0:
        scene = cv2.GaussianBlur(scene, (0, 0), settings.blur)

    # 3. The camera: random noise, then whole numbers from 0 to 255.
    scene = scene + rng.normal(0, settings.noise, scene.shape)
    return np.clip(np.round(scene), 0, 255).astype(np.uint8)
