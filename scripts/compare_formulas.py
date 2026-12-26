"""Compare formulas for area, circularity and aspect ratio on shapes whose true values are known.

Prints the tables used in docs/WALKTHROUGH.md. Run from the project folder:

    python -m scripts.compare_formulas
"""

import math

import cv2
import numpy as np

from particle_analyzer.measurement import measure_particles

DRAWINGS_PER_SHAPE = 200  # each one at a random position and angle
CANVAS = 130

# name: (kind, length, width)
SHAPES = {
    "Circle, 10 px": ("ellipse", 10, 10),
    "Circle, 30 px": ("ellipse", 30, 30),
    "Circle, 80 px": ("ellipse", 80, 80),
    "Ellipse, 60 x 20 px": ("ellipse", 60, 20),
    "Square, 30 px": ("rectangle", 30, 30),
}


def draw(kind: str, length: float, width: float, rng: np.random.Generator) -> np.ndarray:
    """1 in every pixel whose centre is inside the shape."""
    rows, columns = np.indices((CANVAS, CANVAS))
    dx, dy = (np.stack([columns, rows]).T - CANVAS / 2 - rng.uniform(-0.5, 0.5, 2)).T
    angle = rng.uniform(0, math.pi)
    along = 2 * (dx * math.cos(angle) + dy * math.sin(angle)) / length
    across = 2 * (dy * math.cos(angle) - dx * math.sin(angle)) / width
    if kind == "ellipse":
        return (along**2 + across**2 <= 1).astype(np.uint8)
    return ((np.abs(along) <= 1) & (np.abs(across) <= 1)).astype(np.uint8)


def true_values(kind: str, length: float, width: float) -> tuple[float, float]:
    """Area and circularity, from geometry."""
    if kind == "ellipse":
        area = math.pi / 4 * length * width
        # An ellipse has no exact formula for the perimeter. Ramanujan's is right to many digits.
        a, b = length / 2, width / 2
        h = ((a - b) / (a + b)) ** 2
        perimeter = math.pi * (a + b) * (1 + 3 * h / (10 + math.sqrt(4 - 3 * h)))
    else:
        area, perimeter = length * width, 2 * (length + width)
    return area, 4 * math.pi * area / perimeter**2


def fitted_rectangle(drawing: np.ndarray) -> float:
    """Aspect ratio of the smallest rectangle around the shape, the usual OpenCV way."""
    (outline,), _ = cv2.findContours(drawing, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    _centre, sides, _angle = cv2.minAreaRect(outline)
    return max(sides) / min(sides)


def compare_area_and_circularity(rng: np.random.Generator) -> None:
    print("| Shape | Area: pixels | Area: contour | Circularity: true | crossings | contour |")
    print("|---|---|---|---|---|---|")
    for name, shape in SHAPES.items():
        area, circularity = true_values(*shape)
        results = []
        for _ in range(DRAWINGS_PER_SHAPE):
            drawing = draw(*shape, rng)
            (ours,) = measure_particles(drawing.astype(np.int32))
            (outline,), _ = cv2.findContours(drawing, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            contour_area = cv2.contourArea(outline)
            contour_circularity = 4 * math.pi * contour_area / cv2.arcLength(outline, True) ** 2
            results.append((ours.area, contour_area, ours.circularity, contour_circularity))
        pixels, contour, crossings, walked = np.mean(results, axis=0)
        print(
            f"| {name} | {pixels / area - 1:+.1%} | {contour / area - 1:+.1%} "
            f"| {circularity:.2f} | {crossings:.2f} | {walked:.2f} |"
        )


def compare_aspect_ratio(rng: np.random.Generator) -> None:
    """The largest error is shown, because a wrong angle happens only now and then."""
    print("| True aspect ratio | Largest error: spread | Largest error: rectangle |")
    print("|---|---|---|")
    for ratio in (1.0, 1.1, 1.2, 1.5, 2.0):
        length, width = 30 * math.sqrt(ratio), 30 / math.sqrt(ratio)
        errors = []
        for _ in range(DRAWINGS_PER_SHAPE):
            drawing = draw("ellipse", length, width, rng)
            (ours,) = measure_particles(drawing.astype(np.int32))
            errors.append((ours.aspect_ratio / ratio - 1, fitted_rectangle(drawing) / ratio - 1))
        spread, rectangle = np.abs(errors).max(axis=0)
        print(f"| {ratio} | {spread:.0%} | {rectangle:.0%} |")


def main() -> None:
    rng = np.random.default_rng(0)
    compare_area_and_circularity(rng)
    print()
    compare_aspect_ratio(rng)


if __name__ == "__main__":
    main()
