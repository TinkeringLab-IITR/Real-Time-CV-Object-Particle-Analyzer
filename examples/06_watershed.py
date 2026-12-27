"""Splitting touching particles (distance transform + watershed)."""
import pathlib
import sys

import cv2
import numpy as np

# usage: script.py [image] [ratio] [per-blob|global]
path = sys.argv[1] if len(sys.argv) > 1 else "samples/02_touching_overlapping.png"
ratio = float(sys.argv[2]) if len(sys.argv) > 2 else 0.65  # seed cutoff, fraction of peak
mode = sys.argv[3] if len(sys.argv) > 3 else "per-blob"

img = cv2.imread(path)
if img is None:
    raise SystemExit(f"Could not read {path}")

# same mask pipeline as before
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 0)
_, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
if cv2.countNonZero(mask) > mask.size / 2:
    mask = cv2.bitwise_not(mask)
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
n_blobs = n_cc - 1
dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)

# seeds = centres of particles
seeds = np.zeros_like(mask)
if mode == "global":
    # one cutoff for everything, so small particles can get lost
    seeds[dist >= ratio * dist.max()] = 255
else:
    # cutoff relative to each blob's own peak
    for i in range(1, n_cc):
        x, y, bw, bh, _ = stats[i]
        box = (slice(y, y + bh), slice(x, x + bw))
        blob = cc[box] == i
        d = dist[box]
        seeds[box][blob & (d >= ratio * d[blob].max())] = 255

# watershed markers: 1 = background, 2+ = seeds, 0 = to be decided
n_labels, markers = cv2.connectedComponents(seeds)
markers += 1
markers[(mask > 0) & (seeds == 0)] = 0
markers = cv2.watershed(img, markers)  # boundaries come back as -1

labels = np.where(markers >= 2, markers - 1, 0).astype(np.float32)
# give boundary pixels back to a neighbour, otherwise particles shrink
ridge = (markers == -1) & (mask > 0)
labels[ridge] = cv2.dilate(labels, np.ones((3, 3), np.uint8))[ridge]
labels = labels.astype(np.int32)

areas = np.bincount(labels.ravel())[1:]
areas = areas[areas > 0]
count = len(areas)

print(f"mode={mode}  split ratio={ratio}")
print(f"blobs in the mask (what contours would count): {n_blobs}")
print(f"particles after watershed:                      {count}")
if count:
    diam = np.sqrt(4 * areas / np.pi)  # equivalent circle diameter
    print(f"equivalent diameter  median {np.median(diam):.2f} px   "
          f"min {diam.min():.1f}   max {diam.max():.1f}")

# colour each particle and draw the boundaries in black
rng = np.random.default_rng(1)
palette = rng.integers(60, 255, (n_labels + 1, 3)).astype(np.uint8)
palette[0] = 0
overlay = cv2.addWeighted(img, 0.4, palette[labels], 0.6, 0)
result = np.where(labels[..., None] > 0, overlay, img)
result[markers == -1] = 0


def tile(im, text):
    im = cv2.resize(im, (420, int(im.shape[0] * 420 / im.shape[1])),
                    interpolation=cv2.INTER_NEAREST)
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(im, (0, 0), (420, 24), (0, 0, 0), -1)
    cv2.putText(im, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return im


dist_vis = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
grid = np.vstack([
    np.hstack([tile(mask, f"mask ({n_blobs} blobs)"), tile(dist_vis, "distance transform")]),
    np.hstack([tile(seeds, "seeds"), tile(result, f"watershed ({count} particles)")]),
])

out = pathlib.Path("results")
out.mkdir(exist_ok=True)
cv2.imwrite(str(out / "06_watershed_grid.png"), grid)
cv2.imshow("watershed", grid)
cv2.waitKey(0)
cv2.destroyAllWindows()