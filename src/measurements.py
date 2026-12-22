import cv2
import numpy as np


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