"""Unit tests for Week 1 preprocessing and OpenCV contour detection."""

import math

import cv2
import numpy as np
import pytest

from src.preprocess import PreprocessConfig, preprocess_image, to_grayscale
from src.segment_cv import analyze_image, detect_contours, draw_detections
from src.synthetic import generate_synthetic_particles


def test_to_grayscale_rejects_empty() -> None:
    with pytest.raises(ValueError):
        to_grayscale(np.array([]))


def test_synthetic_particle_count_and_area() -> None:
    radii = (15, 22, 30, 35)
    image, placed = generate_synthetic_particles(radii=radii, noise_std=0.0, seed=7)
    cfg = PreprocessConfig(use_clahe=False, blur_kernel=3, open_iterations=0, close_iterations=0)

    detections, _, _ = analyze_image(image, preprocess_config=cfg, min_area_px=50.0)

    assert len(detections) == len(placed)

    expected_areas = sorted(math.pi * (r ** 2) for _, _, r in placed)
    measured_areas = sorted(det.area_px for det in detections)

    for measured, expected in zip(measured_areas, expected_areas):
        assert measured == pytest.approx(expected, rel=0.12)


def test_dark_on_light_noisy_particles() -> None:
    radii = (16, 24, 28, 20, 32)
    image, placed = generate_synthetic_particles(
        radii=radii, dark_on_light=True, noise_std=6.0, seed=12
    )
    cfg = PreprocessConfig(invert=True, threshold_method="otsu", blur_kernel=5)

    detections, _, annotated = analyze_image(image, preprocess_config=cfg, min_area_px=100.0)

    assert len(detections) == len(placed)
    assert annotated.shape == image.shape
    assert annotated.dtype == np.uint8


def test_min_area_filters_small_dust() -> None:
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(mask, (50, 50), 20, 255, -1)  # area ~ 1256 px
    cv2.circle(mask, (150, 150), 2, 255, -1)  # dust ~ 12 px

    detections = detect_contours(mask, min_area_px=100.0)

    assert len(detections) == 1
    assert detections[0].area_px > 900.0


def test_exclude_borders_drops_clipped_particle() -> None:
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(mask, (5, 100), 15, 255, -1)  # clipped at left border
    cv2.circle(mask, (120, 100), 15, 255, -1)  # fully inside

    with_borders = detect_contours(mask, min_area_px=50.0, exclude_borders=False)
    without_borders = detect_contours(mask, min_area_px=50.0, exclude_borders=True)

    assert len(with_borders) == 2
    assert len(without_borders) == 1


def test_draw_detections_accepts_grayscale() -> None:
    gray = np.zeros((120, 120), dtype=np.uint8)
    cv2.circle(gray, (60, 60), 18, 255, -1)
    _, mask = preprocess_image(gray, PreprocessConfig(use_clahe=False, blur_kernel=3))
    detections = detect_contours(mask, min_area_px=50.0)
    annotated = draw_detections(gray, detections)

    assert annotated.shape == (120, 120, 3)


def test_adaptive_threshold_works_for_both_polarities() -> None:
    for dark_on_light in (False, True):
        image, placed = generate_synthetic_particles(
            radii=(10, 14, 18), dark_on_light=dark_on_light, seed=21
        )
        cfg = PreprocessConfig(
            use_clahe=False,
            blur_kernel=3,
            threshold_method="adaptive",
            adaptive_block_size=45,
            adaptive_c=6,
            invert=dark_on_light,
        )
        detections, _, _ = analyze_image(image, preprocess_config=cfg, min_area_px=50.0)
        assert len(detections) == len(placed)


def test_max_area_and_empty_draw() -> None:
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(mask, (50, 50), 10, 255, -1)  # ~314 px
    cv2.circle(mask, (140, 140), 30, 255, -1)  # ~2827 px

    filtered = detect_contours(mask, min_area_px=100.0, max_area_px=1000.0)
    assert len(filtered) == 1

    empty_img = draw_detections(np.zeros((100, 100, 3), dtype=np.uint8), [])
    assert empty_img.shape == (100, 100, 3)


