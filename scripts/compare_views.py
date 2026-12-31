"""How similar are two frames of the same place, and of two different places?

    python -m scripts.compare_views

SAME_VIEW in particle_analyzer/video.py lies between the two.
"""

from dataclasses import replace

import numpy as np

from particle_analyzer.backends import ClassicalBackend
from particle_analyzer.synthetic import SyntheticSettings, make_image
from particle_analyzer.video import SAME_VIEW, thumbnail, view_similarity

VIEW = SyntheticSettings(size_spread=0.35)
WIDTH = VIEW.image_width


def view_of(image: np.ndarray) -> np.ndarray:
    return thumbnail(ClassicalBackend().segment(image))


def main() -> None:
    rng = np.random.default_rng(0)

    print("The same sample, moved to the side, with new camera noise:")
    print("  still visible   lowest similarity")
    strips = [
        make_image(replace(VIEW, image_width=3 * WIDTH, particle_count=120), seed=seed).image
        for seed in range(5)
    ]
    for moved in (0.0, 0.1, 0.25, 0.4, 0.5, 0.6, 0.8):
        shift = round(moved * WIDTH)
        scores = []
        for strip in strips:
            noisy = np.clip(strip + rng.normal(0, 8, strip.shape), 0, 255).astype(np.uint8)
            scores.append(
                view_similarity(view_of(strip[:, :WIDTH]), view_of(noisy[:, shift : shift + WIDTH]))
            )
        print(f"  {1 - moved:>10.0%}   {min(scores):>12.2f}")

    print(f"\nTwo different samples (at {SAME_VIEW} or more they are taken for the same):")
    print("  particles per view   highest similarity   wrongly the same")
    for count in (2, 5, 10, 15, 30, 60):
        settings = replace(VIEW, particle_count=count)
        scores = []
        for pair in range(40):
            # The true labels, because finding the particles first would only cost time here.
            old, new = (make_image(settings, seed=2 * pair + side).labels for side in (0, 1))
            scores.append(view_similarity(thumbnail(old), thumbnail(new)))
        wrong = np.mean(np.array(scores) >= SAME_VIEW)
        print(f"  {count:>18}   {max(scores):>18.2f}   {wrong:>16.0%}")


if __name__ == "__main__":
    main()
