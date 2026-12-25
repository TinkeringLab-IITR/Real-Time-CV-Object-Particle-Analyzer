"""How long does a photo take, and what does shrinking large ones change about the sizes?

Prints the table in docs/WALKTHROUGH.md. Run from the project folder:

    python -m scripts.measure_speed
"""

import time

import cv2
import numpy as np

from particle_analyzer.analysis import analyze
from particle_analyzer.backends import Backend, ClassicalBackend, segment_photo
from particle_analyzer.synthetic import SyntheticSettings, make_image
from particle_analyzer.yolo import YoloBackend

PHOTO_SIZES = [(1280, 960), (2592, 1944), (5184, 3888)]  # 1, 5 and 20 megapixels
SCENE = SyntheticSettings(particle_count=70, size_spread=0.35, min_gap=0, uneven_light=0.3)


def large_photo(width: int, height: int) -> np.ndarray:
    """The same particles with more pixels, and new noise in every one of them."""
    scene = cv2.resize(make_image(SCENE, 1).image, (width, height), interpolation=cv2.INTER_CUBIC)
    noise = np.random.default_rng(0).normal(0, 5, scene.shape)
    return np.clip(scene + noise, 0, 255).astype(np.uint8)


def main() -> None:
    yolo = YoloBackend(YoloBackend.load().network, dark_particles=True)
    backends: list[Backend] = [ClassicalBackend(), yolo]
    print("| Photo | Method | Original size | Shrunk | Particles | D50 changes by |")
    print("|---|---|---|---|---|---|")
    for backend in backends:
        backend.segment(large_photo(640, 480))  # the first call is slow and would spoil the timing
    for width, height in PHOTO_SIZES:
        photo = large_photo(width, height)
        for backend in backends:
            start = time.perf_counter()
            full = analyze(backend.segment(photo), min_diameter=5)
            middle = time.perf_counter()
            small = analyze(segment_photo(backend, photo), min_diameter=5)
            end = time.perf_counter()
            change = np.median(small.diameters) / np.median(full.diameters) - 1
            print(
                f"| {width} x {height} | {backend.name} | {middle - start:.1f} s "
                f"| {end - middle:.1f} s | {len(full.particles)} / {len(small.particles)} "
                f"| {change:+.1%} |"
            )


if __name__ == "__main__":
    main()
