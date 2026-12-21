"""Read (and write) labelled particle images in the YOLO segmentation format.

This is the format that Roboflow calls "YOLOv8" when you export a segmentation dataset, and the one
that Ultralytics YOLOv8-seg trains on (Day 8). A dataset looks like this:

    data.yaml                 names of the classes, e.g. ['particle']
    train/images/a.jpg        the photos
    train/labels/a.txt        one line per particle, same name as the photo
    valid/images/...          (Ultralytics' own layout, images/train and labels/train, works too)

Each line of a label file is one particle outline:

    0 0.412 0.300 0.418 0.296 0.425 0.301 ...
    ^ class number, then x y pairs of the polygon's corners

The x y values are fractions of the image width and height (0 = left or top edge, 1 = right or
bottom edge), so the labels don't change when the image is resized.

Here the outlines are turned into the same kind of label image that the synthetic images and the
watershed give, so `evaluation.compare_labels` can score any method against a hand-labelled photo.
"""

import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml
from skimage.draw import polygon as fill_polygon

IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}

# Roboflow calls the validation part "valid" and Ultralytics calls it "val". Accept both.
SPLIT_NAMES = {
    "train": ["train"],
    "valid": ["valid", "val"],
    "val": ["val", "valid"],
    "test": ["test"],
}


@dataclass(frozen=True)
class Outline:
    """One hand-drawn particle outline.

    `points` are the polygon's corners as (x, y) in pixels, with the same convention as the rest of
    the project: (0, 0) is the *centre* of the top left pixel.
    """

    class_id: int
    points: np.ndarray  # shape (corners, 2)

    @property
    def area(self) -> float:
        """Area of the polygon in pixels², by the shoelace formula.

        Walk around the polygon and add up x₁·y₂ − x₂·y₁ for every side. Half of the total is the
        area: each term is twice the triangle between that side and the origin, and the parts
        outside the polygon cancel. Exact for the polygon, so it doesn't depend on pixels at all.
        """
        x, y = self.points[:, 0], self.points[:, 1]
        return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))

    @property
    def diameter(self) -> float:
        """Equivalent circular diameter, like `Measurement.diameter`."""
        return 2 * math.sqrt(self.area / math.pi)


@dataclass(frozen=True)
class LabelledImage:
    image_path: Path
    image: np.ndarray  # as stored: grey or colour (BGR), 8 or 16 bit
    outlines: list[Outline]
    labels: np.ndarray  # 0 = background, 1 = outlines[0], 2 = outlines[1], ...


def read_class_names(root: Path | str) -> list[str]:
    """The class names from data.yaml. `names` may be a list or a {number: name} table."""
    with open(Path(root) / "data.yaml", encoding="utf-8") as file:
        names = yaml.safe_load(file)["names"]
    if isinstance(names, dict):
        return [names[number] for number in sorted(names)]
    return list(names)


def find_images(root: Path | str, split: str = "valid") -> list[Path]:
    """All photos in one part of the dataset, sorted by name so the order never changes."""
    root = Path(root)
    for name in SPLIT_NAMES.get(split, [split]):
        for folder in (root / name / "images", root / "images" / name):  # Roboflow, Ultralytics
            if folder.is_dir():
                return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    raise FileNotFoundError(f"No '{split}' images under {root}. Is this a YOLOv8 export?")


def label_path(image_path: Path) -> Path:
    """Where the labels of a photo are: the same path with the last 'images' folder replaced by
    'labels' and the ending by .txt. This is the rule Ultralytics itself uses."""
    parts = list(image_path.parts)
    last = len(parts) - 1 - parts[::-1].index("images")
    parts[last] = "labels"
    return Path(*parts).with_suffix(".txt")


def read_outlines(
    path: Path, width: int, height: int, classes: set[int] | None = None
) -> list[Outline]:
    """Read one label file. A photo without a label file has no particles (a 'background' image).

    `classes` keeps only those class numbers, for datasets that also outline, say, the scale bar.
    """
    if not path.exists():
        return []
    outlines = []
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        numbers = line.split()
        if not numbers:
            continue
        class_id, coordinates = int(numbers[0]), [float(n) for n in numbers[1:]]
        if len(coordinates) == 4:
            raise ValueError(
                f"{path}:{line_number} is a box, not an outline. Export the segmentation "
                "(polygon) version of the dataset: boxes don't give particle sizes"
            )
        if len(coordinates) % 2 or len(coordinates) < 6:
            raise ValueError(f"{path}:{line_number} needs x y pairs for at least 3 corners")
        if classes is not None and class_id not in classes:
            continue
        # Hand-drawn corners are sometimes a hair outside the image: keep them on the edge.
        fractions = np.clip(np.array(coordinates).reshape(-1, 2), 0, 1)
        # Fractions measure from the image's outer edge, our pixels from the centre of the first
        # pixel. The centre of the first pixel is half a pixel in from the edge.
        points = fractions * [width, height] - 0.5
        outlines.append(Outline(class_id, points))
    return outlines


def outlines_to_labels(outlines: list[Outline], height: int, width: int) -> np.ndarray:
    """Paint each outline with its number: every pixel whose centre is inside gets it.

    Where outlines overlap, the later one wins, as when one particle lies on top of another.
    """
    labels = np.zeros((height, width), dtype=np.int32)
    for number, outline in enumerate(outlines, start=1):
        rows, columns = fill_polygon(outline.points[:, 1], outline.points[:, 0], labels.shape)
        labels[rows, columns] = number
    return labels


def load_image(path: Path) -> np.ndarray:
    """Read a photo as it is stored, also 16-bit and colour. make_mask handles all of them."""
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Can't read the image {path}")
    return image


def load_dataset(
    root: Path | str, split: str = "valid", classes: set[int] | None = None
) -> Iterator[LabelledImage]:
    """Every photo of one part of the dataset, with its outlines and label image.

    It is a generator: one photo is loaded at a time, so a large dataset doesn't fill the memory.
    """
    for image_path in find_images(root, split):
        image = load_image(image_path)
        height, width = image.shape[:2]
        outlines = read_outlines(label_path(image_path), width, height, classes)
        labels = outlines_to_labels(outlines, height, width)
        yield LabelledImage(image_path, image, outlines, labels)


def save_labelled_image(
    root: Path | str, split: str, name: str, image: np.ndarray, outlines: list[Outline]
) -> Path:
    """Write one photo and its label file in this format, e.g. to train YOLO on synthetic photos."""
    root = Path(root)
    image_path = root / split / "images" / f"{name}.png"  # PNG: no compression artefacts
    image_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(image_path), image)

    height, width = image.shape[:2]
    write_label_file(label_path(image_path), outlines, width, height)
    return image_path


def write_label_file(path: Path, outlines: list[Outline], width: int, height: int) -> None:
    """One line per outline: class number, then the corners as fractions of the image size.

    The exact reverse of `read_outlines`: add back the half pixel, divide by the image size.
    """
    lines = []
    for outline in outlines:
        fractions = (outline.points + 0.5) / [width, height]
        coordinates = " ".join(f"{value:.6f}" for value in fractions.ravel())
        lines.append(f"{outline.class_id} {coordinates}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n" if lines else "")


def write_data_yaml(root: Path | str, class_names: list[str]) -> None:
    """data.yaml with paths relative to the folder it is in, so the dataset can be moved."""
    settings = {
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(class_names),
        "names": class_names,
    }
    with open(Path(root) / "data.yaml", "w", encoding="utf-8") as file:
        yaml.safe_dump(settings, file, sort_keys=False)
