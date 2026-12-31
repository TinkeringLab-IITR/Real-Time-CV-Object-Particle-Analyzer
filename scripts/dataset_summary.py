"""Check a downloaded dataset before using it: how many photos and particles, and how large.

Run from the project folder, with the folder that holds data.yaml:

    python -m scripts.dataset_summary data/raw/my-dataset
"""

import argparse
from pathlib import Path

import numpy as np

from particle_analyzer.dataset import find_images, load_dataset, read_class_names
from particle_analyzer.distribution import summarize


def describe_split(root: Path, split: str) -> None:
    diameters, per_photo, overlapping, empty = [], [], 0, 0
    for sample in load_dataset(root, split):
        diameters += [outline.diameter for outline in sample.outlines]
        per_photo.append(len(sample.outlines))
        empty += not sample.outlines
        # An outline that is partly painted over by a later one lies under another particle.
        painted = np.bincount(sample.labels.ravel(), minlength=len(sample.outlines) + 1)[1:]
        drawn = np.array([outline.area for outline in sample.outlines])
        overlapping += int(np.sum(painted < 0.9 * drawn))
    print(f"\n{split}: {len(per_photo)} photos, {sum(per_photo)} particles "
          f"({empty} photos without any)")
    if diameters:
        summary = summarize(diameters)
        print(f"  particles per photo: {min(per_photo)} to {max(per_photo)}, "
              f"median {np.median(per_photo):.0f}")
        print(f"  diameter in pixels: D10 {summary.d10:.1f}, D50 {summary.d50:.1f}, "
              f"D90 {summary.d90:.1f}, smallest {min(diameters):.1f}, largest {max(diameters):.1f}")
        print(f"  outlines more than 10% covered by another: {overlapping}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="the folder with data.yaml in it")
    args = parser.parse_args()
    print(f"Classes: {read_class_names(args.folder)}")
    for split in ("train", "valid", "test"):
        try:
            find_images(args.folder, split)
        except FileNotFoundError:
            print(f"\n{split}: not in this dataset")
            continue
        describe_split(args.folder, split)


if __name__ == "__main__":
    main()
