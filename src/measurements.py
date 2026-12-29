import cv2
import numpy as np
import pandas as pd


def measure_particle(contour):

    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)

    if area <= 0 or perimeter <= 0:
        return None

    # Equivalent diameter
    diameter = np.sqrt(4 * area / np.pi)

    # Circularity
    circularity = 4 * np.pi * area / perimeter**2

    # Minimum area rotated rectangle
    rect = cv2.minAreaRect(contour)

    width, height = rect[1]

    length = max(width, height)
    breadth = min(width, height)

    if breadth <= 0:
        return None

    aspect_ratio = length / breadth

    # Orientation of the long axis
    angle = rect[2]

    if width < height:
        angle += 90

    angle %= 180

    # Convex hull
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)

    solidity = area / hull_area if hull_area > 0 else 0

    # Extent
    extent = area / (length * breadth)

    # Centroid
    M = cv2.moments(contour)

    if M["m00"] == 0:
        return None

    cx = M["m10"] / M["m00"]
    cy = M["m01"] / M["m00"]

    return {
        "area_px2": area,
        "perimeter_px": perimeter,
        "diameter_px": diameter,
        "length_px": length,
        "width_px": breadth,
        "aspect_ratio": aspect_ratio,
        "circularity": circularity,
        "solidity": solidity,
        "extent": extent,
        "orientation_deg": angle,
        "centroid_x": cx,
        "centroid_y": cy
    }

def measure_instance_map(label_map):

    columns = [
        "particle_id", "area_px2", "diameter_px",
        "length_px", "width_px", "aspect_ratio",
        "touches_border"
    ]

    rows = []
    height, width = label_map.shape

    for particle_id in np.unique(label_map):

        if particle_id <= 0:
            continue

        mask = (label_map == particle_id).astype(np.uint8)

        area = cv2.countNonZero(mask)

        points = cv2.findNonZero(mask)

        length, breadth = sorted(
            cv2.minAreaRect(points)[1], reverse=True
        )

        x, y, w, h = cv2.boundingRect(points)

        rows.append({
            "particle_id": int(particle_id),
            "area_px2": area,
            "diameter_px": np.sqrt(4 * area / np.pi),
            "length_px": length,
            "width_px": breadth,
            "aspect_ratio": length / breadth if breadth > 0 else np.nan,
            "touches_border": (
                x == 0 or y == 0 or
                x + w == width or y + h == height
            )
        })

    return pd.DataFrame(rows, columns=columns)