"""Turn a "COCO Segmentation" export into the YOLO layout the rest of the project reads.

Run from the project folder:

    python -m scripts.convert_coco data/powder-sem/train/_annotations.coco.json \
        data/raw/powder-sem --valid 0.2

Then check it with:  python -m scripts.dataset_summary data/raw/powder-sem
"""

import argparse
from pathlib import Path

from particle_analyzer.coco import convert_coco_to_yolo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("annotations", type=Path, help="the _annotations.coco.json file")
    parser.add_argument("out", type=Path, help="folder to write the YOLO dataset into")
    parser.add_argument("--valid", type=float, default=0.0,
                        help="share of the photos to put into valid/ (e.g. 0.2)")
    parser.add_argument("--seed", type=int, default=0, help="which photos are chosen for valid/")
    args = parser.parse_args()

    dataset = convert_coco_to_yolo(args.annotations, args.out, args.valid, args.seed)
    particles = sum(len(image.outlines) for image in dataset.images)
    print(f"Classes: {dataset.class_names}")
    print(f"Wrote {len(dataset.images)} photos with {particles} outlines to {args.out}")
    if dataset.pieces_dropped:
        print(f"{dataset.pieces_dropped} outlines came in several pieces; kept the largest of each")


if __name__ == "__main__":
    main()
