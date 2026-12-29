import cv2
import numpy as np

from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed


def estimate_polarity(binary):

    h, w = binary.shape

    border_width = max(
        1, int(min(h, w) * 0.05)
    )

    border_mask = np.zeros(
        binary.shape,
        dtype=bool
    )

    border_mask[:border_width, :] = True
    border_mask[-border_width:, :] = True
    border_mask[:, :border_width] = True
    border_mask[:, -border_width:] = True

    border_ratio = np.mean(
        binary[border_mask] > 0
    )

    foreground_ratio = np.mean(
        binary > 0
    )

    score = (
        0.7 * border_ratio
        + 0.3 * foreground_ratio
    )

    return bool(score > 0.5), float(score)


def estimate_min_distance(
    distance,
    threshold_abs=5
):

    preliminary_peaks = peak_local_max(
        distance,
        min_distance=3,
        threshold_abs=threshold_abs,
        exclude_border=False
    )

    if len(preliminary_peaks) == 0:
        return 3, 0.0

    peak_values = distance[
        preliminary_peaks[:, 0],
        preliminary_peaks[:, 1]
    ]

    estimated_radius = np.percentile(
        peak_values, 75
    )

    min_distance = max(
        3,
        int(round(0.65 * estimated_radius))
    )

    return min_distance, float(estimated_radius)


def watershed_segment(
    image,
    min_distance=25,
    threshold_abs=5,
    invert=False
):

    # Grayscale conversion
    if image.ndim == 3:
        gray = cv2.cvtColor(
            image, cv2.COLOR_BGR2GRAY
        )
    else:
        gray = image.copy()

    # Gaussian filtering
    blurred = cv2.GaussianBlur(
        gray, (5, 5), 0
    )

    # Initial Otsu thresholding
    otsu_value, binary = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Estimate polarity
    auto_invert, polarity_score = estimate_polarity(
        binary
    )

    if invert is None:
        invert = auto_invert

    if invert:
        binary = cv2.bitwise_not(binary)

    # Morphological cleaning
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (3, 3)
    )

    cleaned = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        kernel
    )

    cleaned = cv2.morphologyEx(
        cleaned,
        cv2.MORPH_CLOSE,
        kernel
    )

    foreground = cleaned > 0

    markers = np.zeros(
        gray.shape,
        dtype=np.int32
    )

    distance = np.zeros(
        gray.shape,
        dtype=float
    )

    coordinates = np.empty(
        (0, 2),
        dtype=np.intp
    )

    labels = np.zeros_like(markers)

    estimated_radius = None

    # Handle empty or uniform masks
    if foreground.any() and not foreground.all():

        distance = ndi.distance_transform_edt(
            foreground
        )

        # Adaptive minimum distance
        if min_distance is None:

            min_distance, estimated_radius = (
                estimate_min_distance(
                    distance,
                    threshold_abs
                )
            )

        # Detect particle centres
        coordinates = peak_local_max(
            distance,
            min_distance=min_distance,
            threshold_abs=threshold_abs,
            labels=foreground.astype(np.uint8),
            exclude_border=False
        )

        # Generate markers
        for i, (row, col) in enumerate(
            coordinates, start=1
        ):
            markers[row, col] = i

        # Perform Watershed
        if len(coordinates) > 0:

            labels = watershed(
                -distance,
                markers,
                mask=foreground
            )

    count = np.count_nonzero(
        np.unique(labels)
    )

    return {
        "gray": gray,
        "blurred": blurred,
        "threshold": otsu_value,
        "binary": binary,
        "cleaned": cleaned,
        "distance": distance,
        "coordinates": coordinates,
        "markers": markers,
        "labels": labels,
        "count": int(count),
        "invert": invert,
        "polarity_score": polarity_score,
        "min_distance": min_distance,
        "estimated_radius": estimated_radius
    }