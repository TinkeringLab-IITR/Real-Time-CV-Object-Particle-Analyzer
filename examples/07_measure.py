"""Measure every particle and convert pixels to microns."""
import math
import pathlib
import sys

import cv2
import numpy as np
import pandas as pd

COLUMNS = [
    "particle_id",
    "centroid_x_px",
    "centroid_y_px",
    "area_px",
    "equiv_diameter_px",
    "perimeter_px",
    "major_axis_px",
    "minor_axis_px",
    "aspect_ratio",
    "circularity",
    "touches_border",
    "area_um2",
    "equiv_diameter_um",
]


def segment_particles(img, ratio=0.65):
    """Session 6 as a function. Returns a label image: 0 = background, 1..n = particles."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if cv2.countNonZero(mask) > mask.size / 2:
        mask = cv2.bitwise_not(mask)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    seeds = np.zeros_like(mask)
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for i in range(1, n_cc):
        x, y, w, h, _ = stats[i]
        in_blob = cc[y : y + h, x : x + w] == i
        d = dist[y : y + h, x : x + w]
        seeds[y : y + h, x : x + w][in_blob & (d >= ratio * d[in_blob].max())] = 255

    n_labels, markers = cv2.connectedComponents(seeds)
    markers = markers.astype(np.int32) + 1
    markers[(mask > 0) & (seeds == 0)] = 0
    markers = cv2.watershed(img, markers)

    labels = np.where(markers >= 2, markers - 1, 0).astype(np.float32)
    ridge = (markers == -1) & (mask > 0)
    grown = cv2.dilate(labels, np.ones((3, 3), np.uint8))
    labels[ridge] = grown[ridge]
    return labels.astype(np.int32)


def measure(labels, um_per_px=1.0, min_area=30):
    """One row per particle. Lengths scale by um_per_px, areas by um_per_px^2."""
    H, W = labels.shape
    s = um_per_px
    rows = []
    for i in range(1, int(labels.max()) + 1):
        particle = (labels == i).astype(np.uint8)
        area = int(particle.sum())
        if area < min_area:
            continue
        contours, _ = cv2.findContours(particle, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        c = max(contours, key=cv2.contourArea)
        perimeter = cv2.arcLength(c, True)

        if len(c) >= 5:
            try:
                _, (a, b), _ = cv2.fitEllipse(c)
            except cv2.error:
                _, (a, b), _ = cv2.minAreaRect(c)
        else:
            _, (a, b), _ = cv2.minAreaRect(c)
        major, minor = max(a, b), max(min(a, b), 1e-6)

        m = cv2.moments(particle, binaryImage=True)
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
        x, y, w, h = cv2.boundingRect(c)
        eq_d = math.sqrt(4.0 * area / math.pi)
        circ = min(1.0, 4.0 * math.pi * area / (perimeter**2)) if perimeter > 0 else 0.0

        rows.append({
            "particle_id": len(rows) + 1,
            "centroid_x_px": round(cx, 1),
            "centroid_y_px": round(cy, 1),
            "area_px": area,
            "equiv_diameter_px": round(eq_d, 2),
            "perimeter_px": round(perimeter, 1),
            "major_axis_px": round(major, 1),
            "minor_axis_px": round(minor, 1),
            "aspect_ratio": round(major / minor, 3),
            "circularity": round(circ, 3),
            "touches_border": x == 0 or y == 0 or x + w == W or y + h == H,
            "area_um2": round(area * s**2, 3),
            "equiv_diameter_um": round(eq_d * s, 3),
        })
    return pd.DataFrame(rows, columns=COLUMNS)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "samples/01_separated.png"
    um_per_px = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"Could not read {path}")

    labels = segment_particles(img)
    table = measure(labels, um_per_px)

    if table.empty:
        raise SystemExit("No particles found above min_area.")

    pd.set_option("display.width", 200)
    print(table.head(8).to_string(index=False))
    print(f"\nparticles: {len(table)}   (touching the border: {int(table.touches_border.sum())})")
    d = table.equiv_diameter_px
    print(f"equivalent diameter (px):  median {d.median():.2f}   mean {d.mean():.2f}   std {d.std():.2f}")
    print(f"percentiles (px):          D10 {np.percentile(d, 10):.2f}   D50 {np.percentile(d, 50):.2f}   D90 {np.percentile(d, 90):.2f}")
    print(f"in microns (scale {um_per_px} um/px): median diameter {table.equiv_diameter_um.median():.2f} um")
    print(f"mean aspect ratio {table.aspect_ratio.mean():.2f}   mean circularity {table.circularity.mean():.2f}")

    out = pathlib.Path("results")
    out.mkdir(exist_ok=True)
    table.to_csv(out / "07_particles.csv", index=False)

    overlay = img.copy()
    for _, r in table.iterrows():
        cv2.putText(
            overlay,
            str(int(r.particle_id)),
            (int(r.centroid_x_px) - 6, int(r.centroid_y_px) + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )
    cv2.imwrite(str(out / "07_overlay.png"), overlay)
    cv2.imshow("particles with ids", overlay)
    cv2.waitKey(0)
    cv2.destroyAllWindows()