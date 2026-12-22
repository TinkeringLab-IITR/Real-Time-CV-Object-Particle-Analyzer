import cv2
import numpy as np
from pathlib import Path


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
                     adaptive_block_size=51, adaptive_offset=5):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if enhance_contrast:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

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


def watershed_contours(binary, seed_ratio=0.75, min_area=50):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    contours = []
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
            contours.extend(
                contour + offset for contour in external_contours(padded)
            )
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

    return contours


def segment_particles(image, method="contours", min_area=50,
                      seed_ratio=0.75, polarity="dark",
                      repair_mask=False, enhance_contrast=False,
                      threshold_method="otsu", adaptive_block_size=51,
                      adaptive_offset=5):

    binary = preprocess_image(
        image, polarity, repair_mask, enhance_contrast,
        threshold_method, adaptive_block_size, adaptive_offset
    )

    if method == "contours":
        contours = external_contours(binary)

    elif method == "watershed":
        contours = watershed_contours(binary, seed_ratio, min_area)

    else:
        raise ValueError("Invalid segmentation method")

    contours = [
        c for c in contours if cv2.contourArea(c) >= min_area
    ]

    return sorted(contours, key=cv2.contourArea), binary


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
