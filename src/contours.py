"""Contour extraction and basic visualization for Week 1."""

from typing import List, Tuple
import cv2
import numpy as np


def find_particle_contours(
    binary_mask: np.ndarray,
    min_area_px: float = 30.0,
) -> List[np.ndarray]:
    """
    Find outer boundaries of white blobs in a binary mask,
    filtering out small noise regions below `min_area_px`.
    """
    contours, _ = cv2.findContours(
        binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    return [c for c in contours if cv2.contourArea(c) >= min_area_px]


def annotate_contours(
    bgr_frame: np.ndarray,
    contours: List[np.ndarray],
) -> Tuple[np.ndarray, List[float]]:
    """
    Draw contour outlines, bounding boxes, and IDs on a copy of the frame.
    Returns (annotated_image, list_of_pixel_areas).
    """
    annotated = bgr_frame.copy()
    areas_px: List[float] = []

    for idx, contour in enumerate(contours, start=1):
        area = float(cv2.contourArea(contour))
        areas_px.append(area)

        cv2.drawContours(annotated, [contour], -1, (0, 220, 80), 2)
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (255, 190, 0), 1)
        cv2.putText(
            annotated,
            f"#{idx}",
            (x, max(16, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

    cv2.rectangle(annotated, (8, 8), (235, 38), (20, 20, 20), cv2.FILLED)
    cv2.putText(
        annotated,
        f"Objects detected: {len(contours)}",
        (16, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return annotated, areas_px
