import json

import cv2
import numpy as np
import pytest

from particle_analyzer.coco import (
    choose_validation,
    convert_coco_to_yolo,
    polygon_to_outline,
    read_coco,
)
from particle_analyzer.dataset import find_images, load_dataset, read_class_names


def write_coco(folder, annotations, images=None, categories=None):
    """A small COCO export: photos of 40×30 pixels and a JSON file next to them."""
    folder.mkdir(parents=True, exist_ok=True)
    images = images or [{"id": 0, "file_name": "a.jpg", "width": 40, "height": 30}]
    for image in images:
        photo = np.full((image["height"], image["width"]), 50, dtype=np.uint8)
        cv2.imwrite(str(folder / image["file_name"]), photo)
    data = {
        # Roboflow's extra category for the project name comes first, and nothing uses it.
        "categories": categories
        or [{"id": 0, "name": "project"}, {"id": 1, "name": "Powder"}],
        "images": images,
        "annotations": annotations,
    }
    path = folder / "_annotations.coco.json"
    path.write_text(json.dumps(data))
    return path


def square(x, y, side, image_id=0, category_id=1):
    """A square particle as COCO stores it: one flat list of corners, in pixels."""
    corners = [x, y, x + side, y, x + side, y + side, x, y + side]
    return {"image_id": image_id, "category_id": category_id, "segmentation": [corners]}


def test_coco_corners_move_half_a_pixel():
    # COCO's (0, 0) is the outer corner of the image; ours is the centre of the first pixel.
    outline = polygon_to_outline(0, [0, 0, 10, 0, 10, 10])
    assert outline.points.tolist() == [[-0.5, -0.5], [9.5, -0.5], [9.5, 9.5]]
    assert outline.area == 50  # moving a shape doesn't change its area


def test_only_used_categories_become_classes(tmp_path):
    path = write_coco(tmp_path, [square(5, 5, 10)])
    dataset = read_coco(path)
    assert dataset.class_names == ["Powder"]  # the unused "project" category is dropped
    assert dataset.images[0].outlines[0].class_id == 0  # and Powder becomes class 0


def test_outlines_are_grouped_by_photo_and_photos_sorted_by_name(tmp_path):
    images = [
        {"id": 7, "file_name": "b.jpg", "width": 40, "height": 30},
        {"id": 3, "file_name": "a.jpg", "width": 40, "height": 30},
        {"id": 9, "file_name": "c.jpg", "width": 40, "height": 30},
    ]
    annotations = [
        square(1, 1, 4, image_id=7),
        square(10, 1, 4, image_id=7),
        square(1, 1, 6, image_id=3),
    ]
    dataset = read_coco(write_coco(tmp_path, annotations, images))
    assert [image.file_name for image in dataset.images] == ["a.jpg", "b.jpg", "c.jpg"]
    assert [len(image.outlines) for image in dataset.images] == [1, 2, 0]


def test_an_outline_in_pieces_keeps_its_largest_piece(tmp_path):
    split = square(1, 1, 4)
    split["segmentation"].append([20, 5, 30, 5, 30, 15, 20, 15])  # a 10×10 piece beside the 4×4
    dataset = read_coco(write_coco(tmp_path, [split]))
    assert dataset.images[0].outlines[0].area == 100
    assert dataset.pieces_dropped == 1


@pytest.mark.parametrize("segmentation", [{"counts": "abc", "size": [30, 40]}, []])
def test_masks_without_polygons_are_refused(tmp_path, segmentation):
    annotation = {"id": 4, "image_id": 0, "category_id": 1, "segmentation": segmentation}
    with pytest.raises(ValueError, match="Annotation 4 has no polygon"):
        read_coco(write_coco(tmp_path, [annotation]))


def test_validation_photos_are_chosen_the_same_way_every_time():
    chosen = choose_validation(100, 0.2, seed=0)
    assert len(chosen) == 20
    assert chosen == choose_validation(100, 0.2, seed=0)
    assert chosen != choose_validation(100, 0.2, seed=1)
    assert choose_validation(100, 0.0) == set()
    with pytest.raises(ValueError):
        choose_validation(100, 1.0)


def test_converted_dataset_loads_with_the_same_particles(tmp_path):
    """The whole point: after converting, load_dataset gives back exactly the COCO outlines."""
    images = [{"id": i, "file_name": f"p{i}.jpg", "width": 40, "height": 30} for i in range(5)]
    annotations = [square(2 + i, 3, 8 + i, image_id=i) for i in range(5)]
    coco = write_coco(tmp_path / "export", annotations, images)

    convert_coco_to_yolo(coco, tmp_path / "yolo", valid_fraction=0.4)

    assert read_class_names(tmp_path / "yolo") == ["Powder"]
    assert len(find_images(tmp_path / "yolo", "train")) == 3
    assert len(find_images(tmp_path / "yolo", "valid")) == 2
    samples = [s for split in ("train", "valid") for s in load_dataset(tmp_path / "yolo", split)]
    by_name = {sample.image_path.name: sample for sample in samples}
    for i in range(5):
        (outline,) = by_name[f"p{i}.jpg"].outlines
        assert outline.area == pytest.approx((8 + i) ** 2, abs=1e-3)
        assert outline.points.min(axis=0) == pytest.approx([2 + i - 0.5, 2.5], abs=1e-4)


def test_photos_are_copied_byte_for_byte(tmp_path):
    coco = write_coco(tmp_path / "export", [square(5, 5, 10)])
    convert_coco_to_yolo(coco, tmp_path / "yolo")
    copied = tmp_path / "yolo" / "train" / "images" / "a.jpg"
    assert copied.read_bytes() == (tmp_path / "export" / "a.jpg").read_bytes()


def test_the_convert_script(tmp_path, monkeypatch, capsys):
    from scripts import convert_coco

    split = square(1, 1, 4)
    split["segmentation"].append([20, 5, 30, 5, 30, 15])
    coco = write_coco(tmp_path / "export", [split, square(10, 10, 5)])
    monkeypatch.setattr("sys.argv", ["convert", str(coco), str(tmp_path / "yolo")])
    convert_coco.main()
    output = capsys.readouterr().out
    assert "Wrote 1 photos with 2 outlines" in output
    assert "1 outlines came in several pieces" in output
