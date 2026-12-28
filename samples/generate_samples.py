"""Generate synthetic test images WITH ground truth (original data, no downloads).

    python samples/generate_samples.py

Writes PNGs + ground_truth.json + sample_video.mp4 into this folder.
Real microscope images (e.g. from Roboflow Universe) can be dropped in here too.
"""
import json
import pathlib

import cv2
import numpy as np

OUT = pathlib.Path(__file__).parent
SIZE = (480, 640)  # H, W


def place(rng, n, r_range, overlap, size=SIZE, tries=4000):
    """Random circles. overlap=1.0 -> must not touch; <1 -> allowed to overlap."""
    H, W = size
    circles = []
    for _ in range(tries):
        if len(circles) >= n:
            break
        r = rng.uniform(*r_range)
        x, y = rng.uniform(r + 3, W - r - 3), rng.uniform(r + 3, H - r - 3)
        if all(np.hypot(x - cx, y - cy) >= overlap * (r + cr) for cx, cy, cr in circles):
            circles.append((x, y, r))
    return circles


def _disc(layer, x, y, r):
    """Analytically anti-aliased disc: coverage = clip(r - dist + 0.5, 0, 1).
    Unlike cv2.circle this has no radius bias, so ground truth is exact."""
    x0, x1 = int(max(0, x - r - 2)), int(min(layer.shape[1], x + r + 3))
    y0, y1 = int(max(0, y - r - 2)), int(min(layer.shape[0], y + r + 3))
    yy, xx = np.mgrid[y0:y1, x0:x1]
    cov = np.clip(r - np.hypot(xx - x, yy - y) + 0.5, 0, 1) * 255
    layer[y0:y1, x0:x1] = np.maximum(layer[y0:y1, x0:x1], cov.astype(np.uint8))


def render(circles, fg=60, bg=200, noise=4, blur=1.2, illum=0.0, seed=0, ellipse=None):
    rng = np.random.default_rng(seed)
    H, W = SIZE
    img = np.full((H, W), bg, np.float32)
    layer = np.zeros((H, W), np.uint8)  # 0-255 coverage
    for k, (x, y, r) in enumerate(circles):
        if ellipse is not None:
            ax = (int(r * ellipse[k][0]), int(r * ellipse[k][1]))
            cv2.ellipse(layer, (int(x), int(y)), ax, ellipse[k][2], 0, 360, 255, -1, cv2.LINE_AA)
        else:
            _disc(layer, x, y, r)
    a = layer.astype(np.float32) / 255
    img = img * (1 - a) + fg * a
    if illum:
        grad = np.linspace(1 - illum, 1 + illum, W, dtype=np.float32)[None, :]
        img = img * grad
    img = cv2.GaussianBlur(img, (0, 0), blur)
    img += rng.normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def main():
    rng = np.random.default_rng(42)
    truth = {}

    def save(name, circles, **kw):
        img = render(circles, **kw)
        cv2.imwrite(str(OUT / name), img)
        d = [2 * r for _, _, r in circles]
        truth[name] = {"count": len(circles), "mean_diameter_px": round(float(np.mean(d)), 2),
                       "median_diameter_px": round(float(np.median(d)), 2)}

    save("01_separated.png", place(rng, 45, (10, 24), 1.15), seed=1)
    save("02_touching_overlapping.png", place(rng, 40, (12, 22), 0.80), seed=2)
    save("03_light_on_dark.png", place(rng, 45, (10, 24), 1.15), fg=215, bg=35, seed=3)
    save("04_noisy.png", place(rng, 40, (12, 24), 1.15), noise=18, seed=4)
    save("05_uneven_illumination.png", place(rng, 40, (12, 24), 1.15), illum=0.45, seed=5)
    small = place(rng, 30, (6, 10), 1.2)
    big = [c for c in place(rng, 14, (24, 34), 1.2)
           if all(np.hypot(c[0] - s[0], c[1] - s[1]) > c[2] + s[2] + 3 for s in small)]
    save("06_bimodal_sizes.png", small + big, seed=6)
    # elongated, rotated particles
    circ = place(rng, 30, (12, 20), 1.6)
    ell = [(1.0, rng.uniform(0.45, 0.8), rng.uniform(0, 180)) for _ in circ]
    img = render(circ, ellipse=ell, seed=7)
    cv2.imwrite(str(OUT / "07_irregular_ellipses.png"), img)
    truth["07_irregular_ellipses.png"] = {"count": len(circ), "note": "elongated particles"}
    save("08_dense_overlap.png", place(rng, 70, (10, 18), 0.72), seed=8)

    # short video: particles drifting to the right
    base = place(rng, 35, (10, 20), 1.2)
    vw = cv2.VideoWriter(str(OUT / "sample_video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 12, (SIZE[1], SIZE[0]))
    for f in range(36):
        moved = [((x + 2.5 * f) % (SIZE[1] - 30) + 15, y + 0.6 * f % 5, r) for x, y, r in base]
        vw.write(cv2.cvtColor(render(moved, seed=100 + f), cv2.COLOR_GRAY2BGR))
    vw.release()

    (OUT / "ground_truth.json").write_text(json.dumps(truth, indent=2))
    print("wrote", len(truth), "images + video")


if __name__ == "__main__":
    main()