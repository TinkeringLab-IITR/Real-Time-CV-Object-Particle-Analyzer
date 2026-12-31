"""Compare three ways to threshold, on synthetic images where the right answer is known.

Prints a table and saves docs/images/preprocessing.png. Run from the project folder:

    python -m scripts.compare_thresholds
"""

from pathlib import Path

import cv2
import numpy as np

from particle_analyzer.preprocessing import PreprocessSettings, ThresholdMethod, make_mask
from particle_analyzer.synthetic import SyntheticSettings, make_image

IMAGES_PER_CASE = 5
PICTURE = Path("docs/images/preprocessing.png")

CASES = {
    "Easy": SyntheticSettings(),
    "Noisy": SyntheticSettings(noise=15),
    "Low contrast": SyntheticSettings(particle_brightness=170),
    "Out of focus": SyntheticSettings(blur=2.5),
    "Uneven light": SyntheticSettings(uneven_light=0.5),
    "Bright particles, uneven light": SyntheticSettings(
        background=40, particle_brightness=170, uneven_light=0.5
    ),
}
METHODS = {
    "Plain Otsu": PreprocessSettings(flatten=False),
    "Adaptive": PreprocessSettings(method=ThresholdMethod.ADAPTIVE),
    "Flatten + Otsu": PreprocessSettings(),
}


def average_area_error(scene: SyntheticSettings, method: PreprocessSettings) -> float:
    """+0.10 means: the mask covers 10% more area than the particles really do."""
    errors = []
    for seed in range(IMAGES_PER_CASE):
        truth = make_image(scene, seed)
        found = np.count_nonzero(make_mask(truth.image, method))
        errors.append(found / np.count_nonzero(truth.labels) - 1)
    return float(np.mean(errors))


def save_picture() -> None:
    """The uneven-light case: the image, then the mask from each method, side by side."""
    image = make_image(CASES["Uneven light"]).image
    panels = [image, *(make_mask(image, method) for method in METHODS.values())]
    labels = ["Image", *METHODS]
    framed = [cv2.copyMakeBorder(p, 34, 4, 4, 4, cv2.BORDER_CONSTANT, value=128) for p in panels]
    for panel, label in zip(framed, labels, strict=True):
        cv2.putText(panel, label, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 255, 2, cv2.LINE_AA)
    grid = np.vstack([np.hstack(framed[:2]), np.hstack(framed[2:])])
    PICTURE.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(PICTURE), grid)


def main() -> None:
    print("| Area error | " + " | ".join(METHODS) + " |")
    print("|---|" + "---|" * len(METHODS))
    for name, scene in CASES.items():
        errors = (f"{average_area_error(scene, method):+.1%}" for method in METHODS.values())
        print(f"| {name} | " + " | ".join(errors) + " |")
    save_picture()
    print(f"Saved {PICTURE}")


if __name__ == "__main__":
    main()
