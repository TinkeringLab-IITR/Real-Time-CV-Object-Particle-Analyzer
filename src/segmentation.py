import cv2
import numpy as np
from pathlib import Path
from src.mask_contours import component_instance


METHOD_NAMES = {
    "contours": "Contours",
    "watershed": "Watershed",
    "peak_watershed": "Local-peak Watershed",
    "edge_watershed": "Edge-based Watershed"
}


def infer_particle_polarity(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, bright = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = bright > 0
    border = np.zeros(bright.shape, dtype=bool)
    border[[0, -1], :] = True
    border[:, [0, -1]] = True
    fraction = float(np.mean(bright[border]))
    return "light" if fraction < 0.5 or (fraction == 0.5 and np.mean(bright) <= 0.5) else "dark"


def fill_holes(binary):
    padded = cv2.copyMakeBorder(
        binary, 1, 1, 1, 1,
        cv2.BORDER_CONSTANT, value=0
    )

    flood = padded.copy()

    flood_mask = np.zeros(
        (padded.shape[0] + 2, padded.shape[1] + 2),
        dtype=np.uint8
    )

    cv2.floodFill(flood, flood_mask, (0, 0), 255)

    holes = cv2.bitwise_not(flood)
    filled = cv2.bitwise_or(padded, holes)

    return filled[1:-1, 1:-1]

def preprocess_image(image, polarity="dark", repair_mask=False,
                     enhance_contrast=False, threshold_method="otsu",
                     adaptive_block_size=51, adaptive_offset=5, blur_sigma=0.0):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if enhance_contrast:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

    if not np.isfinite(blur_sigma) or blur_sigma < 0:
        raise ValueError("Smoothing must be nonnegative")
    if polarity == "auto":
        polarity = infer_particle_polarity(image)
    if polarity not in ("dark", "light"):
        raise ValueError("Invalid particle polarity")
    blurred = (
        cv2.GaussianBlur(gray, (0, 0), blur_sigma)
        if blur_sigma > 0 else cv2.GaussianBlur(gray, (5, 5), 0)
    )
    if np.ptp(blurred) == 0:
        return np.zeros_like(blurred)

    threshold_type = (
        cv2.THRESH_BINARY_INV if polarity == "dark"
        else cv2.THRESH_BINARY
    )

    if threshold_method == "otsu":
        _, binary = cv2.threshold(
            blurred, 0, 255, threshold_type + cv2.THRESH_OTSU
        )
    elif threshold_method == "adaptive":
        if adaptive_block_size < 3 or adaptive_block_size % 2 == 0:
            raise ValueError("Adaptive window must be an odd integer of at least 3")
        if not np.isfinite(adaptive_offset) or adaptive_offset <= 0:
            raise ValueError("Adaptive contrast offset must be positive")

        offset = adaptive_offset if polarity == "dark" else -adaptive_offset
        binary = cv2.adaptiveThreshold(
            blurred, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            threshold_type,
            adaptive_block_size,
            offset
        )
    else:
        raise ValueError("Invalid threshold method")

    if repair_mask:
        closing_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (5, 5)
        )

        binary = cv2.morphologyEx(
            binary, cv2.MORPH_CLOSE, closing_kernel
        )

        binary = fill_holes(binary)

    opening_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (3, 3)
    )

    return cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, opening_kernel
    )


def external_contours(mask):
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    return list(contours)


def watershed_contours(binary, seed_ratio=0.75, min_area=50, return_instances=False):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    contours = []
    instances = []
    padding = 2

    for component_id in range(1, count):
        x, y, w, h, area = stats[component_id]

        if area < min_area:
            continue

        component = (
            labels[y:y+h, x:x+w] == component_id
        ).astype(np.uint8) * 255

        padded = cv2.copyMakeBorder(
            component, padding, padding, padding, padding,
            cv2.BORDER_CONSTANT, value=0
        )

        distance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)

        seeds = (
            distance >= seed_ratio * distance.max()
        ).astype(np.uint8) * 255

        seed_count, seed_labels = cv2.connectedComponents(seeds)

        offset = np.array([x - padding, y - padding], dtype=np.int32)

        if seed_count <= 2:
            _, components = cv2.connectedComponents(padded)
            for contour in external_contours(padded):
                contours.append(contour + offset)
                instances.append(component_instance(contour, components, x-padding, y-padding))
            continue

        markers = seed_labels + 1
        markers[(padded > 0) & (seeds == 0)] = 0

        watershed_image = cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR)

        cv2.watershed(watershed_image, markers)

        for label in range(2, seed_count + 1):
            region = (
                (markers == label) & (padded > 0)
            ).astype(np.uint8) * 255

            regions = external_contours(region)

            if regions:
                contour = max(regions, key=cv2.contourArea)
                contours.append(contour + offset)
                _, components = cv2.connectedComponents(region)
                instances.append(component_instance(contour, components, x-padding, y-padding))

    return (contours, instances) if return_instances else contours


def segment_particles(image, method="contours", min_area=50,
                      seed_ratio=0.75, polarity="dark",
                      repair_mask=False, enhance_contrast=False,
                      threshold_method="otsu", adaptive_block_size=51,
                      adaptive_offset=5, blur_sigma=0.0,
                      peak_prominence=3.0, edge_sigma=2.5,
                      edge_prominence=4.0, edge_quantile=0.9,
                      edge_support=0.7, return_instances=False):

    if method == "edge_watershed":
        from src.advanced_segmentation import edge_watershed

        contours, mask, instances = edge_watershed(
            image, min_area, edge_sigma, edge_prominence,
            edge_quantile, edge_support, enhance_contrast, return_instances=True
        )
        ordered = sorted(zip(contours, instances), key=lambda item: cv2.contourArea(item[0]))
        contours = [c for c, _ in ordered]
        instances = [m for _, m in ordered]
        return (contours, mask, instances) if return_instances else (contours, mask)

    binary = preprocess_image(
        image, polarity, repair_mask, enhance_contrast,
        threshold_method, adaptive_block_size, adaptive_offset, blur_sigma
    )

    if method == "contours":
        contours = external_contours(binary)
        _, components = cv2.connectedComponents(binary)
        instances = [component_instance(c, components) for c in contours]

    elif method == "watershed":
        contours, instances = watershed_contours(binary, seed_ratio, min_area, return_instances=True)

    elif method == "peak_watershed":
        from src.advanced_segmentation import peak_watershed

        contours, instances = peak_watershed(binary, min_area, peak_prominence, return_instances=True)

    else:
        raise ValueError("Invalid segmentation method")

    ordered = sorted(
        ((c, m) for c, m in zip(contours, instances) if cv2.contourArea(c) >= min_area),
        key=lambda item: cv2.contourArea(item[0])
    )
    contours = [c for c, _ in ordered]
    instances = [m for _, m in ordered]
    return (contours, binary, instances) if return_instances else (contours, binary)


def draw_preview(image, contours, title):
    preview = image.copy()
    cv2.drawContours(preview, contours, -1, (0, 180, 0), 2)

    cv2.putText(
        preview, f"{title}: {len(contours)} particles",
        (20, 35), cv2.FONT_HERSHEY_SIMPLEX,
        0.8, (0, 0, 0), 2
    )

    return preview


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]

    cases = [
        ("clean_particles.png", 5, 5),
        ("overlapping_particles.png", 3, 5)
    ]

    for filename, expected_contours, expected_watershed in cases:
        image = cv2.imread(str(root / "datasets" / filename))

        if image is None:
            raise FileNotFoundError(filename)

        basic, _ = segment_particles(image, "contours")
        watershed, _ = segment_particles(image, "watershed")

        print(f"\nImage: {filename}")
        print("Contour detection:", len(basic))
        print("Watershed detection:", len(watershed))

        assert len(basic) == expected_contours
        assert len(watershed) == expected_watershed

        comparison = cv2.hconcat([
            draw_preview(image, basic, "Contours"),
            draw_preview(image, watershed, "Watershed")
        ])

        output_path = root / "outputs" / f"comparison_{filename}"
        cv2.imwrite(str(output_path), comparison)

    print("\nAll segmentation count tests passed!")
