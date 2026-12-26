import math

import cv2
import numpy as np
import pytest

from particle_analyzer.synthetic import Particle, SyntheticSettings, make_image


def blobs_in(labels):
    """How many separate white areas there are when all particles are painted the same colour."""
    count, _ = cv2.connectedComponents((labels > 0).astype(np.uint8))
    return count - 1  # OpenCV counts the background as one


def test_diameter_of_a_circle_is_its_diameter():
    circle = Particle(x=0, y=0, length=10, width=10, angle_deg=0)
    assert circle.diameter == pytest.approx(10)
    assert circle.area == pytest.approx(math.pi * 25)


def test_diameter_of_an_ellipse_belongs_to_the_circle_with_the_same_area():
    ellipse = Particle(x=0, y=0, length=16, width=4, angle_deg=30)
    assert ellipse.diameter == pytest.approx(8)


def test_same_seed_same_image_other_seed_other_image():
    first, again, other = make_image(seed=1), make_image(seed=1), make_image(seed=2)
    assert first.particles == again.particles
    assert np.array_equal(first.image, again.image)
    assert first.particles != other.particles


def test_image_and_labels_have_the_promised_shape():
    result = make_image(SyntheticSettings(image_width=300, image_height=200, particle_count=5))
    assert result.image.shape == result.labels.shape == (200, 300)
    assert result.image.dtype == np.uint8
    assert set(np.unique(result.labels)) == {0, 1, 2, 3, 4, 5}


def test_every_drawn_particle_has_the_area_it_claims():
    result = make_image(seed=3)
    for number, particle in enumerate(result.particles, start=1):
        drawn = np.count_nonzero(result.labels == number)
        assert drawn == pytest.approx(particle.area, rel=0.03)


def test_drawn_particle_is_in_the_right_place_and_turned_the_right_way():
    settings = SyntheticSettings(particle_count=8, median_diameter=60, max_aspect_ratio=3)
    result = make_image(settings)
    stretched = [
        (number, particle)
        for number, particle in enumerate(result.particles, start=1)
        if particle.length > 1.5 * particle.width  # a near-circle has no clear direction
    ]
    assert len(stretched) >= 3
    for number, particle in stretched:
        # Moments are OpenCV's own way to find the centre and direction of a shape.
        shape = cv2.moments((result.labels == number).astype(np.uint8), binaryImage=True)
        assert shape["m10"] / shape["m00"] == pytest.approx(particle.x, abs=0.5)
        assert shape["m01"] / shape["m00"] == pytest.approx(particle.y, abs=0.5)
        angle = 0.5 * math.atan2(2 * shape["mu11"], shape["mu20"] - shape["mu02"])
        difference = (math.degrees(angle) - particle.angle_deg) % 180  # 0 and 180 are the same
        assert min(difference, 180 - difference) < 2


def test_gap_keeps_particles_apart_and_inside_the_image():
    for seed in range(5):
        result = make_image(seed=seed)
        assert blobs_in(result.labels) == len(result.particles)
        edges = (result.labels[0], result.labels[-1], result.labels[:, 0], result.labels[:, -1])
        assert not any(edge.any() for edge in edges)


def test_negative_gap_lets_particles_overlap():
    settings = SyntheticSettings(particle_count=100, min_gap=-10)
    assert blobs_in(make_image(settings).labels) < 100


def test_sizes_follow_the_requested_distribution():
    settings = SyntheticSettings(
        image_width=800, image_height=600, particle_count=400, median_diameter=12, size_spread=0.3
    )
    log_diameters = [math.log(p.diameter) for p in make_image(settings).particles]
    assert math.exp(np.median(log_diameters)) == pytest.approx(12, rel=0.05)
    assert np.std(log_diameters) == pytest.approx(0.3, rel=0.1)


def test_shape_settings_are_respected():
    equal_circles = SyntheticSettings(size_spread=0, max_aspect_ratio=1)
    for particle in make_image(equal_circles).particles:
        assert particle.length == pytest.approx(30) and particle.width == pytest.approx(30)

    ratios = [
        p.length / p.width for p in make_image(SyntheticSettings(max_aspect_ratio=2)).particles
    ]
    assert 1 <= min(ratios) < 1.3 and 1.7 < max(ratios) <= 2


def test_without_blur_and_noise_there_are_only_two_grey_levels():
    result = make_image(SyntheticSettings(blur=0, noise=0))
    assert set(np.unique(result.image[result.labels == 0])) == {200}
    assert set(np.unique(result.image[result.labels > 0])) == {90}


def test_uneven_light_dims_the_left_side_only():
    settings = SyntheticSettings(particle_count=0, blur=0, noise=0, uneven_light=0.5)
    image = make_image(settings).image
    assert set(image[:, 0]) == {100}
    assert set(image[:, -1]) == {200}


def test_noise_has_the_requested_strength():
    image = make_image(SyntheticSettings(particle_count=0, background=128, noise=8)).image
    assert image.std() == pytest.approx(8, rel=0.03)


@pytest.mark.parametrize(
    "impossible",
    [
        SyntheticSettings(particle_count=2000),
        SyntheticSettings(particle_count=1, median_diameter=600, size_spread=0),
    ],
)
def test_particles_that_cannot_fit_give_a_clear_error(impossible):
    with pytest.raises(ValueError, match="do not fit"):
        make_image(impossible)
