import cv2
import numpy as np


def create_overlay(image, contours, measurements, show_ids=True, instances=None):
    output = image.copy()
    layer = image.copy()

    if not measurements:
        return output

    diameters = np.array([
        particle["diameter_px"] for particle in measurements
    ])

    minimum = diameters.min()
    maximum = diameters.max()

    for particle in measurements:
        index = particle["particle_id"] - 1
        contour = contours[index]
        diameter = particle["diameter_px"]

        normalized = (
            (diameter - minimum) / (maximum - minimum)
            if maximum > minimum else 0.5
        )

        color = cv2.applyColorMap(
            np.array([[int(normalized * 255)]], dtype=np.uint8),
            cv2.COLORMAP_TURBO
        )[0, 0]

        color = tuple(int(value) for value in color)

        if instances is None:
            cv2.drawContours(layer, [contour], -1, color, -1)
        else:
            instance = instances[index]
            layer[instance.slices(image.shape)][instance.pixels] = color

    output = cv2.addWeighted(layer, 0.45, output, 0.55, 0)

    for particle in measurements:
        contour = contours[particle["particle_id"] - 1]

        warning = particle["quality_warning"] != "No warnings"

        border = (0, 0, 255) if warning else (60, 180, 60)

        if instances is None:
            cv2.drawContours(output, [contour], -1, border, 2)
        else:
            instance = instances[particle["particle_id"] - 1]
            boundaries, _ = cv2.findContours(
                instance.pixels.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(output, boundaries, -1, border, 2,
                             offset=(instance.x, instance.y))

        if show_ids:
            x = int(particle["centroid_x"])
            y = int(particle["centroid_y"])

            label = f"P{particle['particle_id']}"

            cv2.putText(
                output, label, (x - 12, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (255, 255, 255), 2
            )

    return output


def size_colorbar(width=400, height=30):
    gradient = np.linspace(
        0, 255, width, dtype=np.uint8
    )

    gradient = np.tile(gradient, (height, 1))

    return cv2.applyColorMap(
        gradient, cv2.COLORMAP_TURBO
    )
