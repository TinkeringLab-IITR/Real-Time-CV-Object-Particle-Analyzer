"""Both backends must behave the same from the outside. YOLO is tested with a pretend network, whose
answers are known exactly. The last test uses the real one."""

import sys

import cv2
import numpy as np
import pytest

from particle_analyzer.backends import (
    CLASSICAL_PRESETS,
    WORKING_SIZE,
    ClassicalBackend,
    segment_photo,
    working_scale,
)
from particle_analyzer.evaluation import compare_labels
from particle_analyzer.preprocessing import PreprocessSettings, make_mask
from particle_analyzer.segmentation import split_touching
from particle_analyzer.synthetic import SyntheticSettings, make_image
from particle_analyzer.yolo import (
    MAX_PARTICLES,
    YoloBackend,
    YoloUnavailable,
    close_edge_gap,
    drop_duplicates,
    fit_photo,
)


class FakeNetwork:
    """Answers like the real network: with boxes, and with 32 basic shapes. Only the first shape is
    used here. It is particle everywhere, so every mask is exactly its box."""

    def __init__(self, boxes=(), confidences=()):
        self.boxes = boxes  # left, top, right, bottom in the prepared photo
        self.confidences = confidences

    def __call__(self, pixels):
        self.pixels = pixels
        candidates = np.zeros((4 + 1 + 32, len(self.boxes)), dtype=np.float32)
        for column, (left, top, right, bottom) in enumerate(self.boxes):
            candidates[:4, column] = (
                (left + right) / 2,
                (top + bottom) / 2,
                right - left,
                bottom - top,
            )
            candidates[4, column] = self.confidences[column]
            candidates[5, column] = 1  # the weight of the first shape
        shapes = np.zeros((32, pixels.shape[2] // 4, pixels.shape[3] // 4), dtype=np.float32)
        shapes[0] = 5
        return [candidates[None], shapes[None]]


# 640 pixels wide, so it isn't scaled. 320 is a multiple of 32, so no grey is added either.
PHOTO = np.full((320, 640), 50, dtype=np.uint8)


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


def test_each_box_becomes_one_numbered_particle():
    network = FakeNetwork([(100, 50, 140, 90), (300, 50, 360, 90)], confidences=[0.5, 0.9])
    labels = YoloBackend(network).segment(PHOTO)
    assert labels.shape == PHOTO.shape
    assert np.all(labels[50:90, 100:140] == 1)
    assert np.all(labels[50:90, 300:360] == 2)
    assert np.count_nonzero(labels) == 40 * 40 + 40 * 60


def test_nothing_found_gives_an_empty_label_image():
    labels = YoloBackend(FakeNetwork()).segment(PHOTO)
    assert labels.shape == PHOTO.shape
    assert labels.dtype == np.int32
    assert not labels.any()


def test_unsure_candidates_are_left_out():
    network = FakeNetwork([(100, 50, 140, 90), (300, 50, 340, 90)], confidences=[0.3, 0.6])
    assert YoloBackend(network).segment(PHOTO).max() == 2
    assert YoloBackend(network, confidence=0.4).segment(PHOTO).max() == 1


@pytest.mark.parametrize("confidences", [[0.9, 0.5], [0.5, 0.9]])
def test_where_masks_overlap_the_more_confident_one_wins(confidences):
    network = FakeNetwork([(100, 50, 200, 90), (180, 50, 280, 90)], confidences)
    labels = YoloBackend(network).segment(PHOTO)
    winner = 120 if confidences[0] > confidences[1] else 260  # a column only the winner covers
    assert labels[70, 190] == labels[70, winner]
    assert len(np.unique(labels)) == 3  # background and both particles


def test_a_particle_found_twice_counts_once():
    boxes = np.array([[0, 0, 100, 100], [5, 0, 105, 100], [60, 0, 160, 100]], dtype=float)
    assert drop_duplicates(boxes) == [0, 2]  # the third shares only a quarter with the first
    assert drop_duplicates(np.empty((0, 4))) == []


@pytest.mark.parametrize("shape", [(768, 1024), (1024, 768), (333, 1000), (50, 70), (640, 640)])
def test_photos_of_any_shape_fit_the_network(shape):
    prepared, inside = fit_photo(np.zeros(shape, dtype=np.uint8))
    assert max(prepared.shape) == 640
    assert all(side % 32 == 0 for side in prepared.shape)
    assert not prepared[inside].any()  # the photo, which is black
    assert np.count_nonzero(prepared == 114) == prepared.size - prepared[inside].size


def test_results_have_the_place_and_size_of_the_original_photo():
    # 1280 x 1000 becomes 640 x 500, with 6 rows of grey on top and 6 below.
    network = FakeNetwork([(100, 106, 200, 206)], confidences=[0.9])
    labels = YoloBackend(network).segment(np.full((1000, 1280), 50, dtype=np.uint8))
    rows, columns = np.nonzero(labels)
    found = (columns.min(), rows.min(), columns.max() + 1, rows.max() + 1)
    assert np.allclose(found, (200, 200, 400, 400), atol=1)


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


def test_the_network_always_gets_three_channels_from_0_to_1():
    network = FakeNetwork()
    photo_16_bit = np.linspace(0, 4000, 320 * 640).reshape(320, 640).astype(np.uint16)
    YoloBackend(network).segment(photo_16_bit)
    assert network.pixels.shape == (1, 3, 320, 640)
    assert network.pixels.dtype == np.float32
    assert network.pixels.max() == 1  # 12-bit values are stretched, not cut off


def test_crowded_photos_are_not_cut_short():
    boxes = [(x, y, x + 8, y + 8) for y in range(0, 300, 12) for x in range(0, 630, 12)]
    assert len(boxes) > 351  # the most in one of our photos, and above the usual limit of 300
    expected = min(len(boxes), MAX_PARTICLES)
    labels = YoloBackend(FakeNetwork(boxes, [0.9] * len(boxes))).segment(PHOTO)
    assert labels.max() == expected


@pytest.mark.parametrize("confidence", [0, 1, -0.2, 1.5])
def test_impossible_confidence_is_refused(confidence):
    with pytest.raises(ValueError, match="between 0 and 1"):
        YoloBackend(FakeNetwork(), confidence)


def test_a_clear_message_when_onnx_runtime_is_not_installed(monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)  # makes the import fail
    with pytest.raises(YoloUnavailable, match="requirements.txt"):
        YoloBackend.load()


def test_a_clear_message_when_the_weights_are_missing(tmp_path):
    with pytest.raises(YoloUnavailable, match="train_yolo"):
        YoloBackend.load(tmp_path / "missing.onnx")


# --- YOLO, for real -----------------------------------------------------------------------------


def test_the_trained_network_finds_bright_round_particles():
    """Not a measure of quality (scripts/compare_backends.py is), only: does it work at all?"""
    scene = SyntheticSettings(particle_count=20, background=40, particle_brightness=170)
    truth = make_image(scene, seed=0)
    score = compare_labels(YoloBackend.load().segment(truth.image), truth.labels)
    assert score.recall > 0.5 and score.precision > 0.5


def test_dark_particles_are_shown_to_the_network_as_bright():
    network = FakeNetwork()
    YoloBackend(network, dark_particles=True).segment(PHOTO)  # PHOTO is 50 everywhere
    assert network.pixels == pytest.approx((255 - 50) / 255)


# --- Photos of any size -----------------------------------------------------------------------


class RememberingBackend(ClassicalBackend):
    def segment(self, image):
        self.seen = image.shape
        return super().segment(image)


def test_a_small_photo_is_used_as_it_is():
    image = make_image(seed=1).image
    assert np.array_equal(
        segment_photo(ClassicalBackend(), image), ClassicalBackend().segment(image)
    )


def test_a_large_photo_is_shrunk_but_the_answer_has_its_original_size():
    truth = make_image(SyntheticSettings(particle_count=20), seed=1)
    size = (4 * 640, 4 * 480)
    photo = cv2.resize(truth.image, size, interpolation=cv2.INTER_CUBIC)
    labels = cv2.resize(truth.labels, size, interpolation=cv2.INTER_NEAREST)
    backend = RememberingBackend()
    found = segment_photo(backend, photo)
    assert max(backend.seen) == WORKING_SIZE
    assert found.shape == photo.shape
    score = compare_labels(found, labels)
    assert (score.recall, score.precision) == (1, 1)
    assert np.abs(score.diameter_errors).max() < 0.03


def test_working_scale():
    assert working_scale((480, 640)) == 1
    assert working_scale((2 * WORKING_SIZE, 100, 3)) == 0.5


@pytest.mark.parametrize("shape", [(1, 1), (2, 3), (3, 200), (10, 10), (2, 5000)])
@pytest.mark.parametrize("backend", [*CLASSICAL_PRESETS.values(), YoloBackend(FakeNetwork())])
def test_strange_photo_sizes_do_not_crash(backend, shape):
    photo = np.random.default_rng(0).integers(0, 255, shape, dtype=np.uint8)
    assert segment_photo(backend, photo).shape == shape
