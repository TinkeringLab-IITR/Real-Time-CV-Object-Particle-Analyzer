"""Find the best settings of the classical way for the SEM powder photos.

YOLO learns from the training photos, so for a fair comparison the classical way may use them too:
try a grid of settings on train/ and keep the best. The photos in valid/ are not looked at. Run from
the project folder; it takes a few minutes:

    python -m scripts.tune_classical data/raw/powder-sem
"""

import argparse
import itertools
from pathlib import Path

from particle_analyzer.backends import ClassicalBackend
from particle_analyzer.dataset import load_dataset
from particle_analyzer.evaluation import Score, compare_labels
from particle_analyzer.preprocessing import PreprocessSettings
from scripts.compare_backends import MIN_DIAMETER

FLATTEN = [True, False]
DENOISE_SIZES = [5, 9, 15]
NECK_RATIOS = [0.85, 0.7, 0.55]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="the folder with data.yaml in it")
    args = parser.parse_args()

    # Particles are always bright in these photos. Finding that out from the photo goes wrong when
    # particles cover most of it, so it is told instead.
    backends = {("default settings",): ClassicalBackend()}
    for flatten, denoise, neck in itertools.product(FLATTEN, DENOISE_SIZES, NECK_RATIOS):
        settings = PreprocessSettings(dark_particles=False, flatten=flatten, denoise_size=denoise)
        name = (f"flatten={flatten}", f"denoise={denoise}", f"neck={neck}")
        backends[name] = ClassicalBackend(settings, neck)

    totals = {name: Score(0, 0, []) for name in backends}
    for photo in load_dataset(args.folder, "train"):
        for name, backend in backends.items():
            found = backend.segment(photo.image)
            totals[name] += compare_labels(found, photo.labels, MIN_DIAMETER, skip_cut_off=True)

    print("Best first, on the training photos\n")
    print("| Settings | Found | Correct | F1 |\n|---|---|---|---|")
    for name, score in sorted(totals.items(), key=lambda item: item[1].f1, reverse=True):
        found, correct = f"{score.recall:.1%}", f"{score.precision:.1%}"
        print(f"| {', '.join(name)} | {found} | {correct} | {score.f1:.3f} |")


if __name__ == "__main__":
    main()
