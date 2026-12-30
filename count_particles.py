"""Count and measure separated particles in an image using OpenCV.

Usage: python count_particles.py samples/synthetic_powder.png
"""
import sys
from pathlib import Path

import cv2
import numpy as np

MIN_AREA = 50   # ignore blobs smaller than this many pixels (noise)


def find_particles(gray):
    """Return one contour (outline) per particle."""
    # 1. Blur slightly to remove noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    # 2. Threshold: bright pixels become white, dark ones black.
    #    Otsu's method picks the cut-off brightness automatically.
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # 3. Trace the outline of every white blob
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return [c for c in contours if cv2.contourArea(c) >= MIN_AREA]


def equivalent_diameter(area):
    """Diameter of the circle that has this area."""
    return np.sqrt(4 * area / np.pi)


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python count_particles.py <image>")
    path = Path(sys.argv[1])
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        sys.exit(f"Could not read image: {path}")

    particles = find_particles(gray)
    if not particles:
        sys.exit("No particles found.")

    output = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    diameters = []
    print(f"{'ID':>3} {'Area (px)':>10} {'Diameter (px)':>14}")
    for i, contour in enumerate(particles, start=1):
        area = cv2.contourArea(contour)
        d = equivalent_diameter(area)
        diameters.append(d)
        print(f"{i:>3} {area:>10.0f} {d:>14.1f}")

        x, y, w, h = cv2.boundingRect(contour)
        cv2.drawContours(output, [contour], -1, (0, 255, 0), 2)
        cv2.rectangle(output, (x, y), (x + w, y + h), (0, 165, 255), 1)
        cv2.putText(output, f"{area:.0f}", (x, y - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

    print(f"\nParticles: {len(particles)}")
    print(f"Mean diameter: {np.mean(diameters):.1f} px")

    out_path = Path("outputs") / f"{path.stem}_result.png"
    out_path.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out_path), output)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
