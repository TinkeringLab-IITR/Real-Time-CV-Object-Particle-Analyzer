"""Clean a black/white mask with morphology."""
import pathlib
import sys

import cv2
import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else "samples/test2.jpg"
k = int(sys.argv[2]) if len(sys.argv) > 2 else 5  # kernel size in pixels
if k < 1:
    raise SystemExit("Kernel size must be a positive integer")

img = cv2.imread(path)
if img is None:
    raise SystemExit(f"Could not read {path}")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 0)

# Global Otsu, inverted so dark objects become white
_, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
if cv2.countNonZero(mask) > mask.size / 2:     # objects should be the minority of the picture,
    mask = cv2.bitwise_not(mask)               # so if white covers more than half, flip it
    print("flipped the mask (objects were the majority)")


def count_blobs(m):
    n, _ = cv2.connectedComponents(m)
    return n - 1                               # label 0 is the background


kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

eroded = cv2.erode(mask, kernel)
dilated = cv2.dilate(mask, kernel)
opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)      # erode then dilate: removes specks
closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)     # dilate then erode: fills pinholes
cleaned = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)  # both

steps = [
    ("original mask", mask),
    ("eroded", eroded),
    ("dilated", dilated),
    ("opened", opened),
    ("closed", closed),
    ("opened + closed", cleaned),
]

print(f"kernel = {k}x{k} ellipse")
for name, m in steps:
    white = 100 * cv2.countNonZero(m) / m.size
    print(f"{name:16s} white: {white:5.1f}%   blobs: {count_blobs(m)}")

w = 400


def small(a):
    return cv2.resize(
        a, (w, int(a.shape[0] * w / a.shape[1])), interpolation=cv2.INTER_NEAREST
    )


def label(m, text):
    # Resize mask with INTER_NEAREST first, then draw crisp banner text on top
    out = cv2.cvtColor(small(m), cv2.COLOR_GRAY2BGR)
    cv2.rectangle(out, (0, 0), (out.shape[1], 24), (0, 0, 0), -1)
    cv2.putText(out, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return out


panels = [label(m, name) for name, m in steps]
grid = np.vstack([np.hstack(panels[:3]), np.hstack(panels[3:])])

out = pathlib.Path("results")
out.mkdir(exist_ok=True)
cv2.imwrite(str(out / "04_morphology_grid.png"), grid)

cv2.imshow("morphology", grid)
cv2.waitKey(0)
cv2.destroyAllWindows()