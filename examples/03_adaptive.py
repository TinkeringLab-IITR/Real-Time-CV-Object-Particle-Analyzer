"""Adaptive thresholding, for unevenly lit images."""
import pathlib
import sys

import cv2
import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else "samples/test.jpg"
img = cv2.imread(path)
if img is None:
    raise SystemExit(f"Could not read {path}")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 0)

# inverted everywhere so dark objects come out white
t, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)


def adaptive(block, c=5):
    # block = neighbourhood size (odd), c = how much darker than local mean
    return cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, block, c)


a51 = adaptive(51)
a201 = adaptive(201)

for name, mask in [(f"otsu ({t:.0f})", otsu), ("adaptive 51", a51), ("adaptive 201", a201)]:
    print(f"{name:14s} white: {100 * cv2.countNonZero(mask) / mask.size:5.1f}%")


def tile(im, text):
    # label after resizing, otherwise the text gets tiny on big photos
    im = cv2.resize(im, (500, int(im.shape[0] * 500 / im.shape[1])))
    im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(im, (0, 0), (500, 26), (0, 0, 0), -1)
    cv2.putText(im, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return im


grid = np.vstack([
    np.hstack([tile(gray, "gray"), tile(otsu, "global otsu (inverted)")]),
    np.hstack([tile(a51, "adaptive block=51"), tile(a201, "adaptive block=201")]),
])

out = pathlib.Path("results")
out.mkdir(exist_ok=True)
cv2.imwrite(str(out / "03_adaptive_grid.png"), grid)

cv2.imshow("global vs adaptive", grid)
cv2.waitKey(0)
cv2.destroyAllWindows()