import cv2
import numpy as np

from src.instance_masks import InstanceMask


def component_instance(contour, component_labels, x=0, y=0):
    px, py = contour[0, 0]
    idx = component_labels[py, px]
    if idx == 0:
        raise ValueError("Contour does not belong to a foreground component")
    bx, by, w, h = cv2.boundingRect(contour)
    return InstanceMask.from_mask(
        component_labels[by:by+h, bx:bx+w] == idx, x + bx, y + by
    )


def contour_instance(contour, image_shape):
    x, y, w, h = cv2.boundingRect(contour)
    if x < 0 or y < 0 or x + w > image_shape[1] or y + h > image_shape[0]:
        raise ValueError("Contour lies outside image bounds")
    region = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(region, [contour - np.array([x, y], dtype=np.int32)],
                     -1, 1, cv2.FILLED)
    return InstanceMask(x, y, region > 0)
