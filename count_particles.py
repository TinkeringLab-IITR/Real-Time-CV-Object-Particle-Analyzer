"""Count and measure particles in an image, splitting touching ones.

Usage: python count_particles.py samples/touching_powder.png
Saves an outlined image and a CSV size table in the outputs folder.
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

MIN_AREA = 50        # ignore blobs smaller than this many pixels (noise)
MIN_DISTANCE = 10    # two centres closer than this count as one particle
SEED_SCALE = 0.8     # seed size compared to the particle (0 to 1)


def make_mask(gray):
    """Turn the photo into white particles on a black background."""
    # Blur slightly to reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    # Threshold: Otsu's method picks the cut-off brightness automatically
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Opening: shrink then grow the white areas, which wipes out small specks
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


def find_seeds(mask):
    """Number the centre of each particle 1, 2, 3... Everything else is 0."""
    # Depth = how far each white pixel is from the background
    depth = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    depth = cv2.GaussianBlur(depth, (5, 5), 0)

    # A centre is a pixel that is the deepest one in its neighbourhood
    size = 2 * MIN_DISTANCE + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    deepest_nearby = cv2.dilate(depth, kernel)
    peaks = ((depth == deepest_nearby) & (depth > 2)).astype(np.uint8)
    count, _, _, centres = cv2.connectedComponentsWithStats(peaks)

    # Draw each seed as a circle a bit smaller than its particle
    seeds = np.zeros(mask.shape, dtype=np.int32)
    for i in range(1, count):
        x, y = (int(round(v)) for v in centres[i])
        radius = max(1, int(SEED_SCALE * depth[y, x]))
        cv2.circle(seeds, (x, y), radius, i, thickness=-1)
    return seeds


def split_particles(mask):
    """Use watershed to get one separate mask per particle."""
    seeds = find_seeds(mask)
    background = seeds.max() + 1

    # Watershed input: a number = already known, 0 = please decide
    markers = seeds.copy()
    markers[mask == 0] = background
    # Flood the clean mask, not the grainy photo, so noise cannot bend the walls
    cv2.watershed(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), markers)

    particles = []
    grow = np.ones((3, 3), dtype=np.uint8)
    for i in range(1, background):
        region = (markers == i).astype(np.uint8)
        # Watershed draws a 1 px wall (-1) around each particle; give it back
        region = cv2.dilate(region, grow) & (mask > 0).astype(np.uint8)
        if region.sum() >= MIN_AREA:
            particles.append(region)
    return particles


def outline(region):
    """Largest outline of one particle mask."""
    contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(contours, key=cv2.contourArea)


def measure(region):
    """Area, equivalent diameter and aspect ratio of one particle mask."""
    area = int(region.sum())
    diameter = np.sqrt(4 * area / np.pi)
    # Smallest rotated rectangle around the particle; +1 counts edge pixels fully
    _, (w, h), _ = cv2.minAreaRect(outline(region))
    aspect_ratio = (max(w, h) + 1) / (min(w, h) + 1)
    return {
        "area_px": area,
        "diameter_px": round(float(diameter), 2),
        "aspect_ratio": round(float(aspect_ratio), 2),
    }


def save_csv(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_overlay(gray, particles, path):
    """Save a copy of the photo with every particle outlined and numbered."""
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for i, region in enumerate(particles, start=1):
        contour = outline(region)
        cv2.drawContours(image, [contour], -1, (0, 255, 0), 1)
        x, y, w, h = cv2.boundingRect(contour)
        cv2.putText(image, str(i), (x + w // 2 - 8, y + h // 2 + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    cv2.imwrite(str(path), image)


def main():
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
    else:
        path = Path("samples/touching_powder.png")
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        sys.exit(f"Could not read image: {path}")

    mask = make_mask(gray)
    particles = split_particles(mask)
    if not particles:
        sys.exit("No particles found.")

    rows = [{"id": i, **measure(p)} for i, p in enumerate(particles, start=1)]
    blobs = cv2.connectedComponents(mask)[0] - 1

    print(f"{'ID':>3} {'Area (px)':>10} {'Diameter (px)':>14} {'Aspect ratio':>13}")
    for r in rows:
        print(f"{r['id']:>3} {r['area_px']:>10} {r['diameter_px']:>14.1f} "
              f"{r['aspect_ratio']:>13.2f}")
    print(f"\nBefore splitting: {blobs}")
    print(f"After watershed:  {len(rows)}")
    print(f"Mean diameter:    {np.mean([r['diameter_px'] for r in rows]):.1f} px")

    out = Path("outputs")
    out.mkdir(exist_ok=True)
    save_overlay(gray, particles, out / f"{path.stem}_result.png")
    save_csv(rows, out / f"{path.stem}_sizes.csv")
    print(f"Saved outlined image and size table in {out}/")


if __name__ == "__main__":
    main()
