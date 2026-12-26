import math

import numpy as np
import pytest

from particle_analyzer.dataset import (
    Outline,
    find_images,
    label_path,
    load_dataset,
    outlines_to_labels,
    read_class_names,
    read_outlines,
    save_labelled_image,
    write_data_yaml,
)
from particle_analyzer.evaluation import compare_labels
from particle_analyzer.measurement import measure_particles
from particle_analyzer.synthetic import Particle, SyntheticSettings, make_image


def synthetic_outlines(result) -> list[Outline]:
    return [Outline(0, particle.outline()) for particle in result.particles]


@pytest.fixture
def dataset(tmp_path):
    """A tiny dataset in the Roboflow layout: 2 training and 2 validation photos."""
    settings = SyntheticSettings(particle_count=15, min_gap=0)
    for split, seeds in (("train", (0, 1)), ("valid", (2, 3))):
        for seed in seeds:
            result = make_image(settings, seed=seed)
            outlines = synthetic_outlines(result)
            save_labelled_image(tmp_path, split, f"photo{seed}", result.image, outlines)
    write_data_yaml(tmp_path, ["particle"])
    return tmp_path


def test_the_shoelace_area_of_simple_shapes():
    square = Outline(0, np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=float))
    assert square.area == 100
    triangle = Outline(0, np.array([[0, 0], [4, 0], [0, 3]], dtype=float))
    assert triangle.area == 6
    clockwise = Outline(0, square.points[::-1])  # the direction of the walk doesn't matter
    assert clockwise.area == 100


def test_a_64_corner_outline_has_the_ellipse_area():
    particle = Particle(x=50, y=40, length=40, width=20, angle_deg=30)
    outline = Outline(0, particle.outline())
    assert outline.area == pytest.approx(particle.area, rel=0.002)
    assert outline.points.mean(axis=0) == pytest.approx([50, 40])


def test_label_files_sit_next_to_the_images_folder(tmp_path):
    assert label_path(tmp_path / "valid" / "images" / "a.jpg") == tmp_path / "valid/labels/a.txt"
    # Ultralytics layout, and a folder above that happens to be called "images" too
    photo = tmp_path / "images" / "data" / "images" / "val" / "b.png"
    assert label_path(photo) == tmp_path / "images/data/labels/val/b.txt"


def test_reading_one_label_file(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("0 0.1 0.1 0.5 0.1 0.5 0.5\n\n1 0 0 1 0 1 1 0 1\n")
    first, second = read_outlines(path, width=200, height=100)
    assert first.class_id == 0
    # 0.1 of 200 pixels is 20 from the edge, which is 19.5 from the centre of the first pixel
    assert first.points == pytest.approx(np.array([[19.5, 9.5], [99.5, 9.5], [99.5, 49.5]]))
    assert second.area == pytest.approx(200 * 100)


def test_only_the_chosen_classes(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("0 0.1 0.1 0.5 0.1 0.5 0.5\n3 0.1 0.1 0.5 0.1 0.5 0.5\n")
    assert [o.class_id for o in read_outlines(path, 100, 100, classes={3})] == [3]


def test_corners_just_outside_the_image_are_kept_on_the_edge(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("0 -0.01 0 1.02 0 1 1\n")
    (outline,) = read_outlines(path, 100, 100)
    assert outline.points.min() == -0.5 and outline.points.max() == 99.5


def test_a_photo_without_labels_has_no_particles(tmp_path):
    assert read_outlines(tmp_path / "missing.txt", 100, 100) == []


@pytest.mark.parametrize(
    "line, message",
    [("0 0.5 0.5 0.2 0.2", "box"), ("0 0.1 0.1 0.2 0.2 0.3", "pairs"), ("0 0.1 0.1", "pairs")],
)
def test_lines_that_are_not_outlines_are_refused(tmp_path, line, message):
    path = tmp_path / "a.txt"
    path.write_text(line + "\n")
    with pytest.raises(ValueError, match=message):
        read_outlines(path, 100, 100)


def test_painting_outlines_uses_pixel_centres():
    square = Outline(0, np.array([[1, 1], [3, 1], [3, 3], [1, 3]], dtype=float))
    labels = outlines_to_labels([square], height=5, width=5)
    assert np.count_nonzero(labels) == 9  # pixels 1, 2 and 3 in both directions
    assert labels[2, 2] == 1 and labels[0, 0] == 0


def test_the_later_outline_wins_where_they_overlap():
    first = Outline(0, np.array([[0, 0], [5, 0], [5, 5], [0, 5]], dtype=float))
    second = Outline(0, first.points + 3)
    labels = outlines_to_labels([first, second], height=10, width=10)
    assert labels[4, 4] == 2 and labels[1, 1] == 1


def test_class_names_as_a_list_or_a_table(tmp_path):
    write_data_yaml(tmp_path, ["particle", "scale bar"])
    assert read_class_names(tmp_path) == ["particle", "scale bar"]
    (tmp_path / "data.yaml").write_text("names:\n  1: bubble\n  0: crystal\n")
    assert read_class_names(tmp_path) == ["crystal", "bubble"]


def test_finding_images_in_both_layouts(tmp_path):
    for folder in ("valid/images", "images/train"):
        (tmp_path / folder).mkdir(parents=True)
    for name in ("b.JPG", "a.png", "notes.txt"):
        (tmp_path / "valid/images" / name).write_bytes(b"")
    (tmp_path / "images/train/c.tif").write_bytes(b"")
    assert [p.name for p in find_images(tmp_path, "val")] == ["a.png", "b.JPG"]
    assert [p.name for p in find_images(tmp_path, "train")] == ["c.tif"]
    with pytest.raises(FileNotFoundError, match="test"):
        find_images(tmp_path, "test")


def test_round_trip_gives_back_the_true_particles(dataset):
    """Write synthetic photos as a dataset, read them back, and compare with the original truth."""
    samples = list(load_dataset(dataset, "valid"))
    assert [s.image_path.name for s in samples] == ["photo2.png", "photo3.png"]
    for sample, seed in zip(samples, (2, 3), strict=True):
        truth = make_image(SyntheticSettings(particle_count=15, min_gap=0), seed=seed)
        assert np.array_equal(sample.image, truth.image)
        score = compare_labels(sample.labels, truth.labels)
        assert score.recall == 1 and score.precision == 1
        assert max(abs(e) for e in score.diameter_errors) < 0.02
        # The polygon areas, without any pixels, are the drawn areas to 0.1%
        true_diameters = [p.diameter for p in truth.particles]
        outline_diameters = [o.diameter for o in sample.outlines]
        assert outline_diameters == pytest.approx(true_diameters, rel=0.001)


def test_the_label_image_can_be_measured_like_any_other(dataset):
    sample = next(load_dataset(dataset, "train"))
    measured = sorted(m.diameter for m in measure_particles(sample.labels))
    from_outlines = sorted(o.diameter for o in sample.outlines)
    assert measured == pytest.approx(from_outlines, rel=0.05)
    assert math.isclose(np.median(measured), np.median(from_outlines), rel_tol=0.01)


def test_data_yaml_points_at_folders_next_to_it(dataset):
    text = (dataset / "data.yaml").read_text()
    assert "train: train/images" in text and "val: valid/images" in text
    assert read_class_names(dataset) == ["particle"]


def test_an_image_that_cannot_be_read(tmp_path):
    (tmp_path / "valid/images").mkdir(parents=True)
    (tmp_path / "valid/images/broken.png").write_bytes(b"not a png")
    with pytest.raises(ValueError, match="Can't read"):
        list(load_dataset(tmp_path))


def test_the_two_dataset_scripts_work_together(tmp_path, monkeypatch, capsys):
    from scripts import dataset_summary, make_synthetic_dataset

    monkeypatch.setattr("sys.argv", ["make", str(tmp_path), "--images", "10"])
    make_synthetic_dataset.main()
    assert len(find_images(tmp_path, "train")) == 7
    monkeypatch.setattr("sys.argv", ["summary", str(tmp_path)])
    dataset_summary.main()
    output = capsys.readouterr().out
    assert "Classes: ['particle']" in output and "valid: 2 photos" in output
