"""Compare the classical way with YOLO on real photos, against outlines drawn by a person.

Uses only the photos in valid/, which neither of the two has seen. A last table turns it around:
synthetic images, which the classical way was built on and YOLO has never seen. Prints the tables in
docs/WALKTHROUGH.md and saves docs/images/backends.png. Run from the project folder:

    python -m scripts.compare_backends data/raw/powder-sem
"""

import argparse
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from particle_analyzer.backends import Backend, ClassicalBackend
from particle_analyzer.dataset import LabelledImage, load_dataset
from particle_analyzer.evaluation import Score, compare_labels
from particle_analyzer.measurement import measure_particles
from particle_analyzer.preprocessing import PreprocessSettings, to_grayscale
from particle_analyzer.synthetic import SyntheticSettings, make_image
from particle_analyzer.yolo import DEFAULT_WEIGHTS, YoloBackend

MIN_DIAMETER = 15  # pixels. Smaller particles are left out of the main table, see DATASET.md
PICTURE = Path("docs/images/backends.png")
PICTURE_PHOTOS = 3

# Chosen by scripts/tune_classical.py on the training photos.
TUNED = ClassicalBackend(
    PreprocessSettings(dark_particles=False, flatten=False, denoise_size=9), neck_ratio=0.7
)

CROWDED = {"particle_count": 90, "min_gap": -6}
SYNTHETIC = {
    "Dark, apart": SyntheticSettings(),
    "Dark, crowded": SyntheticSettings(**CROWDED),
    "Bright, crowded": SyntheticSettings(**CROWDED, background=40, particle_brightness=170),
}
IMAGES_PER_SCENE = 5


@dataclass
class Result:
    """How one backend did on all photos."""

    score: Score = Score(0, 0, [])
    count_errors: list[float] = field(default_factory=list)  # one per photo. +0.1: 10% too many
    d50_errors: list[float] = field(default_factory=list)  # one per photo. +0.1: 10% too large
    seconds: list[float] = field(default_factory=list)


def counted_diameters(labels: np.ndarray, min_diameter: float) -> np.ndarray:
    """What the app would use for the size distribution. Cut-off particles are already left out."""
    diameters = np.array([particle.diameter for particle in measure_particles(labels)])
    return diameters[diameters >= min_diameter]


def add_photo(
    result: Result, found: np.ndarray, truth: np.ndarray, min_diameter: float, seconds: float
) -> None:
    result.score += compare_labels(found, truth, min_diameter, skip_cut_off=True)
    result.seconds.append(seconds)
    true_sizes = counted_diameters(truth, min_diameter)
    found_sizes = counted_diameters(found, min_diameter)
    if true_sizes.size == 0:
        return  # a percentage of zero particles has no meaning
    result.count_errors.append(found_sizes.size / true_sizes.size - 1)
    if found_sizes.size:
        result.d50_errors.append(float(np.median(found_sizes) / np.median(true_sizes) - 1))


def typical(errors: list[float]) -> str:
    """The middle one when sorted by size, ignoring the sign: half of the photos do better."""
    return f"{np.median(np.abs(errors)):.1%}" if errors else "-"


def print_table(results: dict[str, Result]) -> None:
    print("| Method | Found | Correct | F1 | Size error | Count error | D50 error | Time |")
    print("|---|---|---|---|---|---|---|---|")
    for name, result in results.items():
        score = result.score
        print(
            f"| {name} | {score.recall:.1%} | {score.precision:.1%} | {score.f1:.2f} "
            f"| {typical(score.diameter_errors)} | {typical(result.count_errors)} "
            f"| {typical(result.d50_errors)} | {np.median(result.seconds):.2f} s |"
        )


def print_synthetic_table(backends: dict[str, Backend]) -> None:
    print("| Found / correct | " + " | ".join(backends) + " |")
    print("|---|" + "---|" * len(backends))
    for scene, settings in SYNTHETIC.items():
        cells = []
        for backend in backends.values():
            total = Score(0, 0, [])
            for seed in range(IMAGES_PER_SCENE):
                truth = make_image(settings, seed)
                found = backend.segment(truth.image)
                total += compare_labels(found, truth.labels, MIN_DIAMETER, skip_cut_off=True)
            cells.append(f"{total.recall:.1%} / {total.precision:.1%}")
        print(f"| {scene} | " + " | ".join(cells) + " |")


def save_picture(photos: list[LabelledImage], backends: dict[str, Backend]) -> None:
    """One row per photo: the photo, the hand-drawn answer, and what each method found."""
    colours = np.random.default_rng(3).integers(70, 256, (5000, 3), dtype=np.uint8)
    colours[0] = 0
    rows = []
    for photo in photos:
        panels = {
            "Photo": cv2.cvtColor(to_grayscale(photo.image), cv2.COLOR_GRAY2BGR),
            "By hand": colours[photo.labels],
        }
        for name, backend in backends.items():
            panels[name] = colours[backend.segment(photo.image)]
        rows.append(np.hstack([_framed(title, panel) for title, panel in panels.items()]))
    PICTURE.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(PICTURE), np.vstack(rows))


def _framed(title: str, panel: np.ndarray) -> np.ndarray:
    small = cv2.resize(panel, (400, 300), interpolation=cv2.INTER_AREA)
    framed = cv2.copyMakeBorder(small, 28, 4, 4, 4, cv2.BORDER_CONSTANT, value=(90, 90, 90))
    font, white = cv2.FONT_HERSHEY_SIMPLEX, (255, 255, 255)
    return cv2.putText(framed, title, (8, 21), font, 0.65, white, 1, cv2.LINE_AA)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="the folder with data.yaml in it")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    args = parser.parse_args()

    backends: dict[str, Backend] = {
        "Classical, default": ClassicalBackend(),
        "Classical, tuned": TUNED,
        "YOLOv8-seg": YoloBackend.load(args.weights),
    }
    photos = list(load_dataset(args.folder, "valid"))
    for backend in backends.values():
        backend.segment(photos[0].image)  # the first call is slow and would spoil the timing

    main_results = {name: Result() for name in backends}
    all_sizes = {name: Result() for name in backends}
    for photo in photos:
        for name, backend in backends.items():
            start = time.perf_counter()
            found = backend.segment(photo.image)
            seconds = time.perf_counter() - start
            add_photo(main_results[name], found, photo.labels, MIN_DIAMETER, seconds)
            add_photo(all_sizes[name], found, photo.labels, 0, seconds)

    first = next(iter(main_results.values())).score.true_count
    print(f"{len(photos)} photos, {first} particles of at least {MIN_DIAMETER} pixels\n")
    print_table(main_results)
    print(f"\nAll sizes: {next(iter(all_sizes.values())).score.true_count} particles\n")
    print_table(all_sizes)

    print("\nSynthetic images\n")
    chosen_backends = [name for name in backends if name != "Classical, tuned"]  # tuned for SEM
    print_synthetic_table({name: backends[name] for name in chosen_backends})

    # Evenly spread over the photos, so that nobody picks the ones that look best.
    chosen = photos[:: len(photos) // PICTURE_PHOTOS][:PICTURE_PHOTOS]
    save_picture(chosen, {name: b for name, b in backends.items() if name != "Classical, default"})
    print(f"\nSaved {PICTURE}")


if __name__ == "__main__":
    main()
