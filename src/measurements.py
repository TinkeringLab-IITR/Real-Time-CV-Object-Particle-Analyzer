import cv2
import math
import numpy as np
from pathlib import Path
from src.segmentation import segment_particles
from src.mask_contours import contour_instance


def calibration_from_reference(length_um, length_px):
    if not all(math.isfinite(v) and v > 0 for v in (length_um, length_px)):
        raise ValueError("Calibration values must be positive and finite")
    return length_um / length_px


def boundary_geometry(pixels):
    contours, hierarchy = cv2.findContours(
        pixels.astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
    )
    perimeter = sum(cv2.arcLength(c, True) for c in contours)
    polygon_area = 0.0
    for i, contour in enumerate(contours):
        depth = 0
        parent = hierarchy[0, i, 3]
        while parent >= 0:
            depth += 1
            parent = hierarchy[0, parent, 3]
        polygon_area += (-1 if depth % 2 else 1) * cv2.contourArea(contour)
    circularity = (
        4 * math.pi * max(0.0, polygon_area) / perimeter**2
        if perimeter > 0 else 0.0
    )
    _, (a, b), _ = cv2.minAreaRect(np.concatenate(contours))
    major_axis, minor_axis = max(a, b), min(a, b)
    aspect_ratio = major_axis / minor_axis if minor_axis > 0 else 0.0
    return perimeter, circularity, aspect_ratio, minor_axis


def measure_instances(instances, image_shape, scale=None, shape_profile="rounded",
                      area_source="instance_mask"):
    measurements = []
    height, width = image_shape[:2]

    if scale is not None and (not math.isfinite(scale) or scale <= 0):
        raise ValueError("Invalid calibration scale")

    for particle_id, instance in enumerate(instances, start=1):
        instance.slices(image_shape)
        area = instance.area
        diameter = instance.diameter
        cx, cy = instance.centroid
        perimeter, circularity, aspect_ratio, minor_axis = boundary_geometry(instance.pixels)
        x, y, w, h = instance.bounds
        warnings = []

        if x <= 0 or y <= 0 or x + w >= width or y + h >= height:
            warnings.append("Touches image boundary")

        if perimeter <= 0 or minor_axis <= 0:
            warnings.append("Boundary geometry under-resolved")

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
            "area_source": area_source,
            "quality_warning": "; ".join(warnings) if warnings else "No warnings"
        })

    return measurements


def measure_particles(contours, image_shape, scale=None,
                      shape_profile="rounded", instances=None):
    if instances is None:
        instances = [contour_instance(c, image_shape) for c in contours]
        source = "rasterized_contour"
    else:
        if len(instances) != len(contours):
            raise ValueError("Contour and instance mask counts must match")
        source = "instance_mask"
    return measure_instances(instances, image_shape, scale, shape_profile, source)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]

    image = cv2.imread(str(root / "datasets" / "clean_particles.png"))

    if image is None:
        raise FileNotFoundError("Sample image not found")

    contours, _, instances = segment_particles(image, "contours", return_instances=True)

    scale = calibration_from_reference(50, 100)

    results = measure_particles(contours, image.shape, scale, instances=instances)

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
