import cv2
import numpy as np

from src.mask_contours import component_instance
from skimage.measure import regionprops
from skimage.morphology import h_maxima
from skimage.segmentation import watershed


def contours_from_labels(labels, min_area):
    for region in regionprops(labels):
        if region.area < min_area:
            continue
        y, x, y1, x1 = region.bbox
        mask = region.image.astype(np.uint8) * 255
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        _, components = cv2.connectedComponents(mask)
        for contour in contours:
            if cv2.contourArea(contour) >= min_area:
                instance = component_instance(contour, components, x, y)
                yield contour + np.array([x, y], dtype=np.int32), (y, x, y1, x1), instance


def peak_watershed(binary, min_area=50, prominence=3.0, return_instances=False):
    if not np.isfinite(prominence) or prominence <= 0:
        raise ValueError("Peak prominence must be positive")
    if not np.any(binary):
        return ([], []) if return_instances else []
    padded = cv2.copyMakeBorder(
        binary, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0
    )
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)
    maxima = h_maxima(distance, prominence) & (distance >= 3)
    count, markers = cv2.connectedComponents(maxima.astype(np.uint8))
    n, components, stats, _ = cv2.connectedComponentsWithStats(padded)
    represented = set(np.unique(components[markers > 0]))
    for idx in range(1, n):
        x, y, w, h, area = stats[idx]
        if idx in represented or area < min_area:
            continue
        block = distance[y:y+h, x:x+w]
        local = components[y:y+h, x:x+w] == idx
        yy, xx = np.unravel_index(
            np.argmax(np.where(local, block, -1)), block.shape
        )
        markers[y + yy, x + xx] = count
        count += 1
    labels = watershed(-distance, markers, mask=padded > 0)[1:-1, 1:-1]
    regions = list(contours_from_labels(labels, min_area))
    contours = [c for c, _, _ in regions]
    instances = [m for _, _, m in regions]
    return (contours, instances) if return_instances else contours


def edge_watershed(image, min_area=50, sigma=2.5, prominence=4.0,
                   quantile=0.9, boundary_support=0.7,
                   enhance_contrast=False, return_instances=False):
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Edge smoothing must be positive")
    if not np.isfinite(prominence) or prominence <= 0:
        raise ValueError("Peak prominence must be positive")
    if not 0 < quantile < 1 or not 0 <= boundary_support <= 1:
        raise ValueError("Invalid edge sensitivity or boundary support")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if enhance_contrast:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    blur = cv2.GaussianBlur(gray, (0, 0), sigma)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(gx, gy)
    high = max(8, float(np.quantile(gradient, quantile)))
    edges = cv2.Canny(blur, high * 0.4, high, L2gradient=True)
    accepted = np.zeros(gray.shape, dtype=np.uint8)
    if not np.any(edges):
        return ([], accepted, []) if return_instances else ([], accepted)
    padded = cv2.copyMakeBorder(
        255 - edges, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0
    )
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    maxima = h_maxima(distance, prominence) & (distance >= 3)
    count, markers = cv2.connectedComponents(maxima.astype(np.uint8))
    if count <= 1:
        return ([], accepted, []) if return_instances else ([], accepted)
    labels = watershed(gradient, markers)
    near_edge = cv2.dilate(
        edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    ) > 0
    height, width = gray.shape
    contours = []
    instances = []
    for contour, (y, x, y1, x1), instance in contours_from_labels(labels, min_area):
        rim = np.zeros((y1-y, x1-x), dtype=np.uint8)
        shifted = contour - np.array([x, y], dtype=np.int32)
        cv2.drawContours(rim, [shifted], -1, 1, 1)
        if x == 0:
            rim[:, 0] = 0
        if y == 0:
            rim[0, :] = 0
        if x1 == width:
            rim[:, -1] = 0
        if y1 == height:
            rim[-1, :] = 0
        total = np.count_nonzero(rim)
        support = np.count_nonzero((rim > 0) & near_edge[y:y1, x:x1]) / max(1, total)
        if total and support >= boundary_support:
            contours.append(contour)
            instances.append(instance)
            cv2.drawContours(accepted, [contour], -1, 255, cv2.FILLED)
    return (contours, accepted, instances) if return_instances else (contours, accepted)
