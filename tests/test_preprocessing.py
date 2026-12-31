import cv2
import numpy as np
import pytest

from particle_analyzer.preprocessing import (
    PreprocessSettings,
    ThresholdMethod,
    clean_mask,
    find_view,
    has_dark_particles,
    make_mask,
    to_grayscale,
)
from particle_analyzer.synthetic import SyntheticSettings, make_image

BRIGHT = {"background": 40, "particle_brightness": 170}


def overlap(mask, labels):
    """Pixels marked in both, divided by pixels marked in either (IoU). 1.0 is a perfect match."""
    found, truth = mask > 0, labels > 0
    return np.count_nonzero(found & truth) / np.count_nonzero(found | truth)


def blobs_in(mask):
    count, _ = cv2.connectedComponents(mask)
    return count - 1


# --- The whole pipeline, against the known answer ---------------------------------------------


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize(
    "scene",
    [
        {},
        {"noise": 15},
        {"particle_brightness": 170},
        {"uneven_light": 0.5},
        {"uneven_light": 0.8},
        {"uneven_light": 0.5, "particle_brightness": 150},
        {"particle_count": 90, "min_gap": 3},
        {"particle_count": 1},
        BRIGHT,
        BRIGHT | {"uneven_light": 0.5},
    ],
    ids=str,
)
def test_mask_matches_the_true_particles(scene, seed):
    truth = make_image(SyntheticSettings(**scene), seed)
    mask = make_mask(truth.image)
    assert mask.shape == truth.image.shape
    assert set(np.unique(mask)) == {0, 255}
    assert blobs_in(mask) == len(truth.particles)
    assert overlap(mask, truth.labels) > 0.97
    assert np.count_nonzero(mask) == pytest.approx(np.count_nonzero(truth.labels), rel=0.025)


@pytest.mark.parametrize("uneven_light", [0, 0.5, 0.8])
def test_large_particles_cut_off_by_the_edge_are_no_problem(uneven_light):
    settings = SyntheticSettings(
        image_width=760,
        image_height=600,
        particle_count=8,
        median_diameter=150,
        size_spread=0.1,
        max_aspect_ratio=1.2,
        uneven_light=uneven_light,
    )
    truth = make_image(settings)
    middle = np.s_[100:-100, 100:-100]
    labels = truth.labels[middle]
    assert labels[0].any() and labels[:, 0].any()  # some really are cut off
    assert overlap(make_mask(truth.image[middle]), labels) > 0.99


@pytest.mark.parametrize("uneven_light", [0, 0.5])
@pytest.mark.parametrize("noise", [0, 5, 15])
@pytest.mark.parametrize("background", [200, 40])
def test_empty_image_gives_an_empty_mask(background, noise, uneven_light):
    settings = SyntheticSettings(
        particle_count=0, background=background, noise=noise, uneven_light=uneven_light
    )
    assert not make_mask(make_image(settings).image).any()


@pytest.mark.filterwarnings("error")  # dividing by zero is only a warning in NumPy
@pytest.mark.parametrize("brightness", [0, 128, 255])
def test_image_of_one_plain_colour_gives_an_empty_mask(brightness):
    assert not make_mask(np.full((50, 80), brightness, np.uint8)).any()


def test_flattening_the_light_is_what_saves_otsu():
    truth = make_image(SyntheticSettings(uneven_light=0.5))
    assert overlap(make_mask(truth.image, PreprocessSettings(flatten=False)), truth.labels) < 0.5
    assert overlap(make_mask(truth.image), truth.labels) > 0.97


def test_adaptive_finds_every_particle_but_draws_them_too_large():
    truth = make_image(SyntheticSettings(uneven_light=0.5))
    mask = make_mask(truth.image, PreprocessSettings(method=ThresholdMethod.ADAPTIVE))
    assert blobs_in(mask) == len(truth.particles)
    assert np.count_nonzero(mask) > 1.05 * np.count_nonzero(truth.labels)


def test_the_callers_image_is_not_changed():
    image = make_image().image
    before = image.copy()
    make_mask(image)
    assert np.array_equal(image, before)


# --- Single steps -----------------------------------------------------------------------------


@pytest.mark.parametrize("uneven_light", [0, 0.8])
@pytest.mark.parametrize("cut_off", [False, True])
@pytest.mark.parametrize("dark", [True, False])
def test_dark_or_bright_particles_are_told_apart(dark, cut_off, uneven_light):
    colours = {} if dark else BRIGHT
    settings = SyntheticSettings(
        particle_count=60, min_gap=0, median_diameter=35, uneven_light=uneven_light, **colours
    )
    image = make_image(settings).image
    if cut_off:
        image = image[80:-80, 80:-80]
    assert has_dark_particles(image, window=81) is dark


def test_dark_or_bright_can_be_set_by_hand():
    image = make_image().image
    automatic = make_mask(image)
    assert np.array_equal(make_mask(image, PreprocessSettings(dark_particles=True)), automatic)
    assert not np.array_equal(make_mask(image, PreprocessSettings(dark_particles=False)), automatic)


def test_single_wild_pixels_are_ignored():
    truth = make_image()
    image = truth.image.copy()
    rng = np.random.default_rng(0)
    rows, columns = rng.integers(0, 480, 2000), rng.integers(0, 640, 2000)
    image[rows, columns] = rng.choice([0, 255], 2000)  # "salt and pepper": broken camera pixels
    assert overlap(make_mask(image), truth.labels) > 0.97


def test_bright_spot_inside_a_particle_is_filled():
    truth = make_image(SyntheticSettings(particle_count=5, median_diameter=60))
    image = truth.image.copy()
    for particle in truth.particles:
        cv2.circle(image, (round(particle.x), round(particle.y)), 8, 220, cv2.FILLED)
    assert overlap(make_mask(image), truth.labels) > 0.97


def test_clean_mask_drops_specks_and_keeps_particles():
    mask = np.zeros((60, 60), np.uint8)
    mask[5:7, 5:7] = 255  # a speck of 2 x 2 pixels
    particle = cv2.circle(np.zeros_like(mask), (35, 35), 12, 255, cv2.FILLED)
    cleaned = clean_mask(mask | particle, opening_size=3)
    assert not cleaned[:10, :10].any()
    assert overlap(cleaned, particle) > 0.98


def test_a_small_hole_is_filled_and_an_open_bay_is_not():
    ring = cv2.circle(np.zeros((100, 100), np.uint8), (50, 50), 20, 255, thickness=6)
    assert clean_mask(ring, opening_size=3)[50, 50] == 255
    ring[50:, 47:54] = 0  # cut it open: now the middle is connected to the background
    assert clean_mask(ring, opening_size=3)[50, 50] == 0


def black_frame(image):
    framed = image.copy()
    framed[:12] = framed[-12:] = framed[:, :12] = framed[:, -12:] = 0
    return framed


def eyepiece(image):
    """What a phone sees through a microscope: a round view, and black around it."""
    height, width = image.shape
    view = cv2.circle(np.zeros_like(image), (width // 2, height // 2), 225, 255, cv2.FILLED)
    return np.where(view > 0, image, 0).astype(np.uint8)


@pytest.mark.parametrize("surround", [black_frame, eyepiece])
def test_a_black_surround_does_not_swallow_the_view(surround):
    truth = make_image(SyntheticSettings(uneven_light=0.3))
    mask = make_mask(surround(truth.image), PreprocessSettings(dark_particles=True))
    middle = (slice(100, 380), slice(180, 460))  # inside the view in both cases
    # 0.92 and 0.83 as long as the black pixels took part in choosing the cut-off.
    assert overlap(mask[middle], truth.labels[middle]) > 0.97


def test_view_is_found_only_where_there_is_a_surround():
    image = make_image().image
    assert find_view(image).all()
    assert find_view(eyepiece(image)).mean() == pytest.approx(np.pi * 225**2 / image.size, abs=0.01)


def test_a_shadow_in_a_corner_is_no_surround():
    assert find_view(make_image(SyntheticSettings(uneven_light=0.8)).image).all()


def test_black_background_between_bright_grains_is_no_surround():
    bright = make_image(SyntheticSettings(background=5, particle_brightness=170)).image
    assert find_view(bright).all()


@pytest.mark.parametrize("brightness", [0, 255])
@pytest.mark.parametrize("shape", [(50, 50), (3, 400), (1, 1)])
def test_photo_of_one_brightness_has_no_particles(brightness, shape):
    settings = PreprocessSettings(dark_particles=True)
    assert not make_mask(np.full(shape, brightness, np.uint8), settings).any()


# --- Kinds of image files ---------------------------------------------------------------------


def test_colour_images_give_the_same_mask_as_grey_ones():
    gray = make_image().image
    expected = make_mask(gray)
    assert np.array_equal(make_mask(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)), expected)
    assert np.array_equal(make_mask(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGRA)), expected)


def test_channels_are_read_in_opencv_order():
    blue = np.zeros((4, 4, 3), np.uint8)
    blue[:, :, 0] = 255
    assert to_grayscale(blue)[0, 0] == 29  # blue looks dark to the eye; red would give 76


def test_12_bit_camera_stored_in_16_bits():
    truth = make_image()
    image = truth.image.astype(np.uint16) * 16  # 0 to 4095: nearly black if read as 16 bits
    assert overlap(make_mask(image), truth.labels) > 0.97


def test_stuck_camera_pixels_do_not_make_a_16_bit_photo_black():
    truth = make_image()
    image = truth.image.astype(np.uint16) * 16
    image[50, 50] = image[200, 300] = 65535  # these two would claim 94% of the grey levels
    assert overlap(make_mask(image), truth.labels) > 0.97


@pytest.mark.parametrize(
    "not_an_image",
    [
        np.zeros((0, 10), np.uint8),
        np.zeros((10, 10), np.float64),
        np.zeros((10, 10, 2), np.uint8),
        np.zeros(10, np.uint8),
    ],
    ids=["empty", "decimals", "two channels", "one row of numbers"],
)
def test_anything_else_gives_a_clear_error(not_an_image):
    with pytest.raises(ValueError, match="Expected"):
        make_mask(not_an_image)
