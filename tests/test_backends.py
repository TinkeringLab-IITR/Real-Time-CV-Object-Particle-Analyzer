"""Both backends must behave the same from the outside. YOLO is tested with a pretend network, so
these tests need neither Ultralytics nor trained weights. The last test uses the real ones, and is
skipped where they are not installed."""

import builtins
from types import SimpleNamespace

import numpy as np
import pytest

from particle_analyzer.backends import ClassicalBackend
from particle_analyzer.evaluation import compare_labels
from particle_analyzer.preprocessing import PreprocessSettings, make_mask
from particle_analyzer.segmentation import split_touching
from particle_analyzer.synthetic import SyntheticSettings, make_image
from particle_analyzer.yolo import (
    DEFAULT_WEIGHTS,
    MAX_PARTICLES,
    YoloBackend,
    YoloUnavailable,
    close_edge_gap,
    paint_masks,
)


class FakeTensor:
    """Has the .cpu().numpy() of a PyTorch tensor."""

    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class FakeModel:
    """Answers like an Ultralytics model, and remembers how it was asked."""

    def __init__(self, masks=None, confidences=()):
        self.masks = masks
        self.confidences = confidences

    def predict(self, photo, **options):
        self.photo, self.options = photo, options
        masks = None if self.masks is None else SimpleNamespace(data=FakeTensor(self.masks))
        boxes = SimpleNamespace(conf=FakeTensor(self.confidences))
        return [SimpleNamespace(masks=masks, boxes=boxes)]


def mask_of(columns, width=6, height=4):
    mask = np.zeros((height, width))
    mask[:, columns] = 1
    return mask


PHOTO = np.full((4, 6), 50, dtype=np.uint8)


# --- Classical --------------------------------------------------------------------------------


def test_classical_backend_is_the_pipeline_from_before():
    image = make_image(SyntheticSettings(particle_count=60, min_gap=-4), seed=2).image
    settings = PreprocessSettings(denoise_size=3)
    expected = split_touching(make_mask(image, settings), 0.7)
    assert np.array_equal(ClassicalBackend(settings, neck_ratio=0.7).segment(image), expected)


def test_classical_backend_finds_synthetic_particles_with_default_settings():
    truth = make_image(SyntheticSettings(), seed=0)
    score = compare_labels(ClassicalBackend().segment(truth.image), truth.labels)
    assert score.recall > 0.95 and score.precision > 0.95


# --- YOLO, with a pretend network ---------------------------------------------------------------


def test_each_mask_becomes_one_numbered_particle():
    model = FakeModel([mask_of([0, 1]), mask_of([4, 5])], confidences=[0.5, 0.9])
    labels = YoloBackend(model).segment(PHOTO)
    assert labels.shape == PHOTO.shape
    assert labels[0].tolist() == [1, 1, 0, 0, 2, 2]


def test_nothing_found_gives_an_empty_label_image():
    labels = YoloBackend(FakeModel()).segment(PHOTO)
    assert labels.shape == PHOTO.shape
    assert labels.dtype == np.int32
    assert not labels.any()


@pytest.mark.parametrize("confidences", [[0.9, 0.5], [0.5, 0.9]])
def test_where_masks_overlap_the_more_confident_one_wins(confidences):
    masks = np.stack([mask_of([0, 1, 2]), mask_of([2, 3, 4])]) > 0
    labels = paint_masks(masks, np.array(confidences))
    winner = 1 if confidences[0] > confidences[1] else 3  # a column that only the winner covers
    assert labels[0, 2] == labels[0, winner]
    assert len(np.unique(labels)) == 3  # background and both particles


@pytest.mark.parametrize("turns", range(4), ids=["top", "right", "bottom", "left"])
def test_particles_that_stop_just_before_the_edge_reach_it(turns):
    labels = np.zeros((20, 20), dtype=np.int32)
    labels[2:8, 3:8] = 1  # two empty rows above it: really cut off
    labels[3:8, 12:17] = 2  # three empty rows: a whole particle near the edge
    closed = np.rot90(close_edge_gap(np.rot90(labels, turns)), -turns)
    assert np.all(closed[:8, 3:8] == 1)
    assert np.array_equal(closed == 2, labels == 2)
    assert np.count_nonzero(closed) == 8 * 5 + 5 * 5  # nothing else was painted
    assert labels[0, 3] == 0  # the original is left alone


def test_the_network_always_gets_an_8_bit_photo_with_three_channels():
    model = FakeModel()
    photo_16_bit = np.linspace(0, 4000, 24).reshape(4, 6).astype(np.uint16)
    YoloBackend(model).segment(photo_16_bit)
    assert model.photo.shape == (4, 6, 3)
    assert model.photo.dtype == np.uint8
    assert model.photo.max() == 255  # 12-bit values are stretched, not cut off


def test_crowded_photos_are_not_cut_short():
    model = FakeModel()
    YoloBackend(model, confidence=0.4).segment(PHOTO)
    assert model.options["max_det"] == MAX_PARTICLES > 351  # the most in one of our photos
    assert model.options["conf"] == 0.4
    assert model.options["retina_masks"] is True


@pytest.mark.parametrize("confidence", [0, 1, -0.2, 1.5])
def test_impossible_confidence_is_refused(confidence):
    with pytest.raises(ValueError, match="between 0 and 1"):
        YoloBackend(FakeModel(), confidence)


def test_a_clear_message_when_ultralytics_is_not_installed(monkeypatch):
    real_import = builtins.__import__

    def without_ultralytics(name, *args, **kwargs):
        if name == "ultralytics":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_ultralytics)
    with pytest.raises(YoloUnavailable, match="requirements-yolo.txt"):
        YoloBackend.load()


# --- YOLO, for real -----------------------------------------------------------------------------


def test_a_clear_message_when_the_weights_are_missing(tmp_path):
    pytest.importorskip("ultralytics")
    with pytest.raises(YoloUnavailable, match="train_yolo"):
        YoloBackend.load(tmp_path / "missing.pt")


def test_the_trained_network_finds_bright_round_particles():
    """Not a measure of quality (scripts/compare_backends.py is), only: does it work at all?"""
    pytest.importorskip("ultralytics")
    if not DEFAULT_WEIGHTS.is_file():
        pytest.skip("no trained weights here")
    scene = SyntheticSettings(particle_count=20, background=40, particle_brightness=170)
    truth = make_image(scene, seed=0)
    score = compare_labels(YoloBackend.load().segment(truth.image), truth.labels)
    assert score.recall > 0.5 and score.precision > 0.5
