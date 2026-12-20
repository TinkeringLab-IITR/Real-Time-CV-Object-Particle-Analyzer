"""Compare ways to separate touching particles, on synthetic images where the answer is known.

Prints the tables used in docs/WALKTHROUGH.md and saves docs/images/splitting.png. Run from the
project folder:

    python -m scripts.compare_splitting
"""

from pathlib import Path

import cv2
import numpy as np

from particle_analyzer.evaluation import Score, compare_labels
from particle_analyzer.preprocessing import PreprocessSettings, make_mask
from particle_analyzer.segmentation import label_blobs, split_touching
from particle_analyzer.synthetic import SyntheticSettings, make_image

IMAGES_PER_CASE = 8
PICTURE = Path("docs/images/splitting.png")

# A negative gap lets particles overlap. It is measured between the circles around them, so round
# particles overlap by up to that many pixels and long ones usually by less.
CASES = {
    "Apart": SyntheticSettings(),
    "Apart, long (3 : 1)": SyntheticSettings(particle_count=30, max_aspect_ratio=3),
    "Touching": SyntheticSettings(particle_count=90, min_gap=0),
    "Overlap up to 6 px": SyntheticSettings(particle_count=90, min_gap=-6),
    "Same, round only": SyntheticSettings(particle_count=90, min_gap=-6, max_aspect_ratio=1),
    "Same, noisy": SyntheticSettings(particle_count=90, min_gap=-6, noise=15),
    "Same, mixed sizes": SyntheticSettings(particle_count=80, min_gap=-6, size_spread=0.5),
    "Overlap up to 10 px": SyntheticSettings(particle_count=90, min_gap=-10),
}
CROWDED = SyntheticSettings(particle_count=200, min_gap=-6, max_aspect_ratio=1.3)


def textbook_watershed(mask: np.ndarray) -> np.ndarray:
    """The recipe from most OpenCV tutorials: one cut-off for the distance, for all particles."""
    depth = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    centres = np.where(depth > 0.5 * depth.max(), 255, 0).astype(np.uint8)
    starts = label_blobs(centres) + 1  # 1 is now background
    unknown = (cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=3) > 0) & (centres == 0)
    starts[unknown] = 0  # 0 means: to be decided
    labels = cv2.watershed(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), starts)
    return np.maximum(labels - 1, 0)  # background and the lines in between become 0


METHODS = {
    "One blob, one particle": label_blobs,
    "Textbook watershed": textbook_watershed,
    "split_touching": split_touching,
}


def total_score(scene: SyntheticSettings, method, settings: PreprocessSettings) -> Score:
    total = Score(0, 0, [])
    for seed in range(IMAGES_PER_CASE):
        truth = make_image(scene, seed)
        total += compare_labels(method(make_mask(truth.image, settings)), truth.labels)
    return total


def describe(score: Score) -> str:
    size_error = np.median(np.abs(score.diameter_errors))
    return f"{score.recall:.1%} / {score.precision:.1%} / {size_error:.1%}"


def save_picture() -> None:
    """The image, then one colour per particle: without and with splitting."""
    image = make_image(CASES["Same, round only"], seed=1).image
    mask = make_mask(image)
    colours = np.random.default_rng(3).integers(70, 256, (1000, 3), dtype=np.uint8)
    colours[0] = 0
    panels = {
        "Image": cv2.cvtColor(image, cv2.COLOR_GRAY2BGR),
        f"Blobs: {label_blobs(mask).max()}": colours[label_blobs(mask)],
        f"After splitting: {split_touching(mask).max()}": colours[split_touching(mask)],
    }
    framed = []
    for title, panel in panels.items():
        panel = cv2.copyMakeBorder(panel, 34, 4, 4, 4, cv2.BORDER_CONSTANT, value=(90, 90, 90))
        place = (8, 25)
        white = (255, 255, 255)
        cv2.putText(panel, title, place, cv2.FONT_HERSHEY_SIMPLEX, 0.8, white, 2, cv2.LINE_AA)
        framed.append(panel)
    PICTURE.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(PICTURE), np.hstack(framed))


def main() -> None:
    print("Found / correct / typical size error\n")
    print("| Scene | " + " | ".join(METHODS) + " |")
    print("|---|" + "---|" * len(METHODS))
    for name, scene in CASES.items():
        scores = (total_score(scene, method, PreprocessSettings()) for method in METHODS.values())
        print(f"| {name} | " + " | ".join(map(describe, scores)) + " |")

    print("\nCrowded: half of the image is covered\n")
    for fill_holes in (True, False):
        settings = PreprocessSettings(dark_particles=True, fill_holes=fill_holes)
        print(
            f"fill_holes={fill_holes}: {describe(total_score(CROWDED, split_touching, settings))}"
        )

    save_picture()
    print(f"\nSaved {PICTURE}")


if __name__ == "__main__":
    main()
