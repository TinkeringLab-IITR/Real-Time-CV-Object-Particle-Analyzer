"""Write synthetic photos as a YOLOv8 segmentation dataset, in the same layout as a Roboflow export.

Useful to try the dataset tools before a real dataset is downloaded, and to train YOLO on
pictures where the answer is exact (Day 8). Run from the project folder:

    python -m scripts.make_synthetic_dataset data/raw/synthetic --images 40
"""

import argparse
from pathlib import Path

from particle_analyzer.dataset import Outline, save_labelled_image, write_data_yaml
from particle_analyzer.synthetic import SyntheticSettings, make_image

# A mix of easy and hard scenes, so a model trained on them doesn't only see one kind.
SCENES = [
    SyntheticSettings(),
    SyntheticSettings(particle_count=90, min_gap=-6),
    SyntheticSettings(particle_count=60, size_spread=0.5, min_gap=0),
    SyntheticSettings(noise=15, uneven_light=0.5),
    # bright, long crystals on a dark background
    SyntheticSettings(
        particle_count=30, max_aspect_ratio=3, background=40, particle_brightness=170
    ),
]
SPLITS = {"train": 0.7, "valid": 0.2, "test": 0.1}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--images", type=int, default=40, help="how many photos in total")
    args = parser.parse_args()

    seed = 0
    for split, share in SPLITS.items():
        for _ in range(max(1, round(args.images * share))):
            result = make_image(SCENES[seed % len(SCENES)], seed=seed)
            outlines = [Outline(0, particle.outline()) for particle in result.particles]
            save_labelled_image(args.folder, split, f"synthetic_{seed:04d}", result.image, outlines)
            seed += 1
    write_data_yaml(args.folder, ["particle"])
    print(f"Wrote {seed} photos to {args.folder}")


if __name__ == "__main__":
    main()
