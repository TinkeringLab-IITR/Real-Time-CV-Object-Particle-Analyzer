import math

import cv2
import numpy as np
import pytest

from particle_analyzer.evaluation import compare_labels
from particle_analyzer.measurement import measure_particles
from particle_analyzer.preprocessing import PreprocessSettings, make_mask
from particle_analyzer.segmentation import label_blobs, split_touching
from particle_analyzer.synthetic import SyntheticSettings, make_image


def discs(*circles, size=(120, 200)):
    """A mask with white discs, each given as (x, y, radius)."""
    rows, columns = np.indices(size)
    inside = [(columns - x) ** 2 + (rows - y) ** 2 <= r**2 for x, y, r in circles]
    return np.where(np.any(inside, axis=0), 255, 0).astype(np.uint8)


def score(scene, images=4, **preprocessing):
    """Photo to labels, compared with the truth, over a few images together."""
    scores = []
    for seed in range(images):
        truth = make_image(SyntheticSettings(**scene), seed)
        mask = make_mask(truth.image, PreprocessSettings(**preprocessing))
        scores.append(compare_labels(split_touching(mask), truth.labels))
    return sum(scores[1:], scores[0])


def test_label_blobs_numbers_each_white_area():
    mask = discs((30, 30, 10), (100, 30, 10), (112, 30, 10))  # the last two touch
    labels = label_blobs(mask)
    assert labels.max() == 2
    assert np.array_equal(labels > 0, mask > 0)


# --- Two discs, where geometry gives the answer ---------------------------------------------------


@pytest.mark.parametrize("radius", [20, 40])
@pytest.mark.parametrize("distance, particles", [(0.5, 1), (0.95, 1), (1.25, 2), (1.6, 2), (2, 2)])
def test_two_equal_discs_are_split_when_the_neck_is_narrow_enough(radius, distance, particles):
    # `distance` is between the centres, in radii. The neck is sqrt(1 - (distance / 2)^2) times as
    # wide as a disc, and that is 85% at a distance of 1.05 radii. The size must not matter.
    mask = discs((60, 60, radius), (60 + distance * radius, 60, radius))
    assert split_touching(mask).max() == particles


def test_the_border_runs_through_the_neck():
    mask = discs((60, 60, 25), (100, 60, 25))
    left, right = measure_particles(split_touching(mask))
    assert left.area == pytest.approx(right.area, rel=0.03)
    assert (left.x + right.x) / 2 == pytest.approx(80, abs=0.5)
    # Each one is a disc without the slice that lies beyond the neck.
    slice_area = 25**2 * math.acos(20 / 25) - 20 * math.sqrt(25**2 - 20**2)
    assert left.area == pytest.approx(math.pi * 25**2 - slice_area, rel=0.02)


def test_a_small_disc_is_split_from_a_large_one():
    mask = discs((60, 60, 40), (111, 60, 12))
    assert sorted(m.area for m in measure_particles(split_touching(mask))) == pytest.approx(
        [math.pi * 12**2, math.pi * 40**2], rel=0.06
    )


def test_a_lower_neck_ratio_splits_less():
    mask = discs((60, 60, 25), (95, 60, 25))  # the neck is 71% as wide as a disc
    assert split_touching(mask, neck_ratio=0.8).max() == 2
    assert split_touching(mask, neck_ratio=0.6).max() == 1


@pytest.mark.parametrize("neck_ratio", [0, 1, -0.5, 1.2])
def test_impossible_neck_ratio_is_rejected(neck_ratio):
    with pytest.raises(ValueError, match="between 0 and 1"):
        split_touching(discs((60, 60, 25)), neck_ratio)


# --- Things that must not happen ------------------------------------------------------------------


def test_every_white_pixel_belongs_to_a_particle_and_no_black_one_does():
    mask = make_mask(make_image(SyntheticSettings(particle_count=90, min_gap=-10)).image)
    assert np.array_equal(split_touching(mask) > 0, mask > 0)


def test_a_pixel_attached_only_by_its_corner_is_not_lost():
    mask = np.zeros((12, 12), np.uint8)
    mask[2:8, 2:8] = 255
    mask[8, 8] = 255
    assert np.array_equal(split_touching(mask), label_blobs(mask))


def test_single_bumpy_grains_are_not_cut_up():
    rng = np.random.default_rng(5)
    rows, columns = np.indices((120, 120)) - 60
    angle, distance = np.arctan2(rows, columns), np.hypot(rows, columns)
    for _ in range(50):
        # A circle of radius 35 with random waves on it.
        waves = sum(
            rng.normal(0, 0.15 / k) * np.cos(k * angle + rng.uniform(0, 2 * math.pi))
            for k in range(2, 8)
        )
        grain = np.where(distance <= 35 * (1 + waves), 255, 0).astype(np.uint8)
        assert split_touching(grain).max() == 1


def test_empty_mask_has_no_particles():
    assert not split_touching(np.zeros((40, 60), np.uint8)).any()


def test_completely_white_mask_does_not_crash():
    assert split_touching(np.full((40, 60), 255, np.uint8)).shape == (40, 60)


# --- Whole photos, against the known answer -------------------------------------------------------


@pytest.mark.parametrize(
    "scene",
    [
        {},
        {"noise": 15},
        {"median_diameter": 12},
        {"max_aspect_ratio": 3, "particle_count": 30},
    ],
    ids=str,
)
def test_particles_that_are_apart_are_left_alone(scene):
    result = score(scene)
    assert result.recall == result.precision == 1


@pytest.mark.parametrize(
    "scene, min_recall",
    [
        ({"min_gap": 0}, 0.99),
        ({"min_gap": -6}, 0.98),
        ({"min_gap": -6, "noise": 15}, 0.98),
        ({"min_gap": -6, "uneven_light": 0.5}, 0.98),
        ({"min_gap": -6, "size_spread": 0.5, "particle_count": 80}, 0.95),
        ({"min_gap": -10}, 0.92),
    ],
    ids=str,
)
def test_touching_particles_are_found_with_the_right_size(scene, min_recall):
    result = score({"particle_count": 90} | scene)
    assert result.recall > min_recall
    assert result.precision > 0.99
    assert abs(np.mean(result.diameter_errors)) < 0.01
    assert np.median(np.abs(result.diameter_errors)) < 0.01


def test_in_a_crowded_image_holes_should_stay_open():
    crowded = {"particle_count": 200, "min_gap": -6, "max_aspect_ratio": 1.3}
    filled = score(crowded, dark_particles=True)
    left_open = score(crowded, dark_particles=True, fill_holes=False)
    assert left_open.recall > 0.92 > filled.recall


def test_with_bright_spots_holes_should_be_filled():
    truth = make_image(SyntheticSettings(particle_count=12, median_diameter=70))
    image = truth.image.copy()
    for particle in truth.particles:
        # Not quite in the middle, so that the ring around it is thicker on one side.
        spot = (round(particle.x + particle.width / 8), round(particle.y))
        cv2.circle(image, spot, round(particle.width / 5), 200, cv2.FILLED)
    filled = split_touching(make_mask(image))
    left_open = split_touching(make_mask(image, PreprocessSettings(fill_holes=False)))
    assert compare_labels(filled, truth.labels).precision == 1
    assert compare_labels(left_open, truth.labels).precision < 1
