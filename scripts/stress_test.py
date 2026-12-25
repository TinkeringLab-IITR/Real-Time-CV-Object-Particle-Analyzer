"""Ten kinds of difficult photo: where do the two methods stop working?

Seven are drawn, each with one thing made worse, so that the true sizes are known. Three are real
photos of metal powder that neither method has seen, with outlines drawn by a person. Prints the
table in docs/WALKTHROUGH.md and saves docs/images/stress.jpg. Run from the project folder:

    python -m scripts.stress_test data/raw/powder-sem
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from particle_analyzer.analysis import analyze
from particle_analyzer.backends import CLASSICAL_PRESETS, Backend, ClassicalBackend
from particle_analyzer.dataset import load_dataset
from particle_analyzer.evaluation import Score, compare_labels
from particle_analyzer.overlay import draw_overlay
from particle_analyzer.preprocessing import to_grayscale
from particle_analyzer.synthetic import SyntheticSettings, make_image
from particle_analyzer.yolo import YoloBackend

PICTURE = Path("docs/images/stress.jpg")
IMAGES_PER_SCENE = 5  # with other random particles each time, so that luck doesn't decide
REAL_PHOTOS = 3
MIN_REAL_DIAMETER = 15  # pixels. The outlines of smaller ones are inexact, see docs/DATASET.md

EASY = "Nothing (for comparison)"
SCENES = {
    EASY: SyntheticSettings(),
    "Very noisy": SyntheticSettings(noise=30),
    "Out of focus": SyntheticSettings(blur=6),
    "Hardly any contrast": SyntheticSettings(particle_brightness=185),
    "Dark on one side": SyntheticSettings(uneven_light=0.8),
    "Overlapping a lot": SyntheticSettings(particle_count=90, min_gap=-14),
    "Needles": SyntheticSettings(particle_count=25, max_aspect_ratio=6),
    "Tiny, 8 pixels": SyntheticSettings(particle_count=150, median_diameter=8),
}

# (photo, true labels) for each image of one kind.
Images = list[tuple[np.ndarray, np.ndarray]]


def drawn_images(settings: SyntheticSettings) -> Images:
    scenes = [make_image(settings, seed) for seed in range(IMAGES_PER_SCENE)]
    return [(scene.image, scene.labels) for scene in scenes]


def try_kind(backend: Backend, images: Images, min_diameter: float) -> tuple[Score, float]:
    """How many particles were found, and how wrong D50 is. +0.1: 10% too large. nan: no result."""
    total = Score(0, 0, [])
    d50_errors = []
    for photo, truth in images:
        found = backend.segment(photo)
        total += compare_labels(found, truth, min_diameter, skip_cut_off=True)
        sizes = analyze(found, min_diameter).diameters
        true_sizes = analyze(truth, min_diameter).diameters
        if sizes.size:
            d50_errors.append(float(np.median(sizes) / np.median(true_sizes) - 1))
    # In more than half of the images nothing was found: then there is no typical error.
    enough = len(d50_errors) > len(images) / 2
    return total, float(np.median(d50_errors)) if enough else float("nan")


def cells(score: Score, d50_error: float) -> str:
    correct = f"{score.precision:.0%}" if score.found_count else "-"
    size = "-" if np.isnan(d50_error) else f"{d50_error:+.1%}"
    return f"{score.recall:.0%} | {correct} | {size}"


def picture_row(title: str, photo: np.ndarray, backends: list[Backend]) -> np.ndarray:
    gray = to_grayscale(photo)
    panels = [cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)]
    for backend in backends:
        overlay = draw_overlay(gray, analyze(backend.segment(photo)))
        panels.append(cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    row = np.hstack([cv2.resize(p, (320, 240), interpolation=cv2.INTER_AREA) for p in panels])
    row = cv2.copyMakeBorder(row, 26, 4, 4, 4, cv2.BORDER_CONSTANT, value=(70, 70, 70))
    font, white = cv2.FONT_HERSHEY_SIMPLEX, (255, 255, 255)
    return cv2.putText(row, title, (8, 19), font, 0.55, white, 1, cv2.LINE_AA)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="the folder with data.yaml in it")
    folder = parser.parse_args().folder

    network = YoloBackend.load().network
    for_drawn = [ClassicalBackend(), YoloBackend(network, dark_particles=True)]
    for_real = [CLASSICAL_PRESETS["Powder in an electron microscope (SEM)"], YoloBackend(network)]

    kinds = {name: (drawn_images(scene), for_drawn, 0) for name, scene in SCENES.items()}
    photos = list(load_dataset(folder, "valid"))
    # Evenly spread over the photos, so that nobody picks the ones that look best.
    for photo in photos[:: len(photos) // REAL_PHOTOS][:REAL_PHOTOS]:
        name = "Real: " + photo.image_path.name.split("_png")[0]
        kinds[name] = ([(photo.image, photo.labels)], for_real, MIN_REAL_DIAMETER)

    print("| What is difficult | Classical: found | correct | D50 | YOLO: found | correct | D50 |")
    print("|---|---|---|---|---|---|---|")
    rows = []
    for name, (images, backends, min_diameter) in kinds.items():
        results = [cells(*try_kind(backend, images, min_diameter)) for backend in backends]
        print(f"| {name} | " + " | ".join(results) + " |")
        if name != EASY:
            rows.append(picture_row(f"{name}: photo, classical, YOLO", images[0][0], backends))

    PICTURE.parent.mkdir(parents=True, exist_ok=True)
    half = len(rows) // 2  # two columns
    cv2.imwrite(str(PICTURE), np.hstack([np.vstack(rows[:half]), np.vstack(rows[half:])]))
    print(f"\nSaved {PICTURE}")


if __name__ == "__main__":
    main()
