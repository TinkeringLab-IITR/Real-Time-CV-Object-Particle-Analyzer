"""Read datasets exported as "COCO Segmentation" and turn them into the YOLO layout.

Roboflow offers YOLOv8 only as boxes for some projects; COCO Segmentation always keeps the outlines.
So COCO is how real datasets come in, and `convert_coco_to_yolo` turns one into the layout that
`dataset.load_dataset` reads and that Ultralytics trains on (Day 8). Everything after this step is
the same for every dataset.

A COCO export is one folder of photos plus one JSON file:

    train/_annotations.coco.json
    train/photo1.jpg ...

The JSON has three lists that point at each other by number:

    "categories":  [{"id": 1, "name": "Powder"}, ...]
    "images":      [{"id": 0, "file_name": "photo1.jpg", "width": 1024, "height": 768}, ...]
    "annotations": [{"image_id": 0, "category_id": 1,
                     "segmentation": [[x1, y1, x2, y2, ...]]}, ...]    one per particle

Unlike YOLO, COCO corners are in pixels, measured from the image's outer top left corner.
"""

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from particle_analyzer.dataset import Outline, label_path, write_data_yaml, write_label_file


@dataclass(frozen=True)
class CocoImage:
    file_name: str
    width: int
    height: int
    outlines: list[Outline]


@dataclass(frozen=True)
class CocoDataset:
    class_names: list[str]  # class number 0, 1, ... in the YOLO files
    images: list[CocoImage]
    pieces_dropped: int  # outlines that came in several pieces: only the largest piece is kept


def polygon_to_outline(class_id: int, flat: list[float]) -> Outline:
    """[x1, y1, x2, y2, ...] in COCO pixels → an Outline in our pixels (centre of first pixel = 0).

    Same half pixel as in `dataset.read_outlines`: COCO's 0 is the outer edge of the image.
    """
    if len(flat) % 2 or len(flat) < 6:
        raise ValueError("A COCO polygon needs x y pairs for at least 3 corners")
    return Outline(class_id, np.array(flat, dtype=float).reshape(-1, 2) - 0.5)


def read_coco(json_path: Path | str) -> CocoDataset:
    """Read the JSON file and group the outlines by photo.

    **Class numbers.** COCO numbers its categories freely; YOLO wants 0, 1, 2, ... Roboflow also
    adds a category for the project name that no particle uses (here "particle-XSeX", next to
    "Powder"). So only categories that at least one outline uses are kept, in order of their id,
    and numbered from 0. For a dataset with one real class, that class becomes 0.

    **Pieces.** An outline may come in several polygons, when another particle lies across it. We
    keep the largest piece: our label images hold one polygon per particle. `pieces_dropped` says
    how often that happened, so it can be reported instead of hidden.
    """
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    annotations = data["annotations"]

    used = sorted({annotation["category_id"] for annotation in annotations})
    names_by_id = {category["id"]: category["name"] for category in data["categories"]}
    class_number = {category_id: number for number, category_id in enumerate(used)}

    outlines_by_image: dict[int, list[Outline]] = {image["id"]: [] for image in data["images"]}
    pieces_dropped = 0
    for annotation in annotations:
        segmentation = annotation["segmentation"]
        if not isinstance(segmentation, list) or not segmentation:
            raise ValueError(
                f"Annotation {annotation.get('id')} has no polygon (a filled mask, 'RLE', or "
                "nothing). Export the dataset as COCO Segmentation with polygons"
            )
        class_id = class_number[annotation["category_id"]]
        pieces = [polygon_to_outline(class_id, flat) for flat in segmentation]
        outlines_by_image[annotation["image_id"]].append(max(pieces, key=lambda o: o.area))
        pieces_dropped += len(pieces) - 1

    images = [
        CocoImage(
            image["file_name"], image["width"], image["height"], outlines_by_image[image["id"]]
        )
        for image in sorted(data["images"], key=lambda image: image["file_name"])
    ]
    return CocoDataset([names_by_id[i] for i in used], images, pieces_dropped)


def choose_validation(count: int, fraction: float, seed: int = 0) -> set[int]:
    """Which photos (by position) go into the validation part.

    Chosen at random but with a fixed seed, so the same photos are chosen on every computer and
    every run: results stay comparable from day to day.
    """
    if not 0 <= fraction < 1:
        raise ValueError("The validation fraction must be at least 0 and less than 1")
    chosen = np.random.default_rng(seed).permutation(count)[: round(count * fraction)]
    return {int(index) for index in chosen}


def convert_coco_to_yolo(
    json_path: Path | str, out_root: Path | str, valid_fraction: float = 0.0, seed: int = 0
) -> CocoDataset:
    """Copy the photos into `out_root` in the YOLO layout and write a label file for each.

    Photos are copied byte for byte, not decoded and saved again, so a JPEG loses nothing more.
    With `valid_fraction` > 0, that share of the photos goes into valid/ instead of train/.
    """
    json_path, out_root = Path(json_path), Path(out_root)
    dataset = read_coco(json_path)
    validation = choose_validation(len(dataset.images), valid_fraction, seed)

    for position, image in enumerate(dataset.images):
        split = "valid" if position in validation else "train"
        target = out_root / split / "images" / image.file_name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(json_path.parent / image.file_name, target)
        write_label_file(label_path(target), image.outlines, image.width, image.height)

    write_data_yaml(out_root, dataset.class_names)
    return dataset
