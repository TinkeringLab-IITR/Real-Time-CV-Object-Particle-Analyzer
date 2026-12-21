import cv2
import math
from pathlib import Path
from src.segmentation import segment_particles


def calibration_from_reference(length_um, length_px):
    if length_um <= 0 or length_px <= 0:
        raise ValueError("Calibration values must be positive")

    return length_um / length_px


def measure_particles(contours, image_shape, scale=None,
                      shape_profile="rounded"):
    measurements = []
    height, width = image_shape[:2]

    if scale is not None and (not math.isfinite(scale) or scale <= 0):
        raise ValueError("Invalid calibration scale")

    for particle_id, contour in enumerate(contours, start=1):
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)

        if area <= 0 or perimeter <= 0:
            continue

        diameter = math.sqrt(4 * area / math.pi)
        circularity = 4 * math.pi * area / perimeter**2

        _, (rect_width, rect_height), _ = cv2.minAreaRect(contour)

        major_axis = max(rect_width, rect_height)
        minor_axis = min(rect_width, rect_height)

        aspect_ratio = major_axis / minor_axis if minor_axis > 0 else 0

        moments = cv2.moments(contour)

        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]

        x, y, w, h = cv2.boundingRect(contour)

        warnings = []

        if x <= 0 or y <= 0 or x + w >= width or y + h >= height:
            warnings.append("Touches image boundary")

        if shape_profile == "rounded":
            if circularity < 0.65:
                warnings.append("Low circularity")

            if aspect_ratio > 3:
                warnings.append("Highly elongated or potentially merged")

        if diameter < 12:
            warnings.append("Small particle - reduced precision")

        measurements.append({
            "particle_id": particle_id,
            "area_px2": area,
            "diameter_px": diameter,
            "perimeter_px": perimeter,
            "aspect_ratio": aspect_ratio,
            "circularity": circularity,
            "centroid_x": cx,
            "centroid_y": cy,
            "area_um2": area * scale**2 if scale is not None else None,
            "diameter_um": diameter * scale if scale is not None else None,
            "perimeter_um": perimeter * scale if scale is not None else None,
            "quality_warning": "; ".join(warnings) if warnings else "No warnings"
        })

    return measurements


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]

    image = cv2.imread(str(root / "datasets" / "clean_particles.png"))

    if image is None:
        raise FileNotFoundError("Sample image not found")

    contours, _ = segment_particles(image, "contours")

    scale = calibration_from_reference(50, 100)

    results = measure_particles(contours, image.shape, scale)

    expected_diameters = [60, 90, 120, 150, 180]

    assert len(results) == len(expected_diameters)

    print("Particle measurement results:\n")

    for result, expected in zip(results, expected_diameters):
        measured = result["diameter_px"]

        error = abs(measured - expected) / expected * 100

        print(
            f"P{result['particle_id']} | "
            f"Diameter: {measured:.2f} px | "
            f"Error: {error:.2f}% | "
            f"Circularity: {result['circularity']:.3f}"
        )

        assert error < 5

    print("\nAll measurement accuracy tests passed!")
