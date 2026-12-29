"""Thresholding a grayscale image into a black/white mask."""
import pathlib
import sys

import cv2
import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else "samples/test.jpg"
img = cv2.imread(path)
if img is None:
    raise SystemExit(f"Could not read {path}")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# plain 127 cutoff first, then let Otsu pick one, with and without blur
_, fixed = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
t_otsu, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
blur = cv2.GaussianBlur(gray, (5, 5), 0)
t_blur, otsu_blur = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

for name, t, mask in [("fixed", 127, fixed), ("otsu", t_otsu, otsu), ("blur+otsu", t_blur, otsu_blur)]:
    white = 100 * cv2.countNonZero(mask) / mask.size
    print(f"{name:10s} cutoff={t:5.1f}  white={white:5.1f}%")

# histogram, 2px per gray level, red line at the Otsu cutoff
hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
plot = np.full((200, 512, 3), 255, np.uint8)
for g, h in enumerate((hist / hist.max() * 190).astype(int)):
    cv2.line(plot, (g * 2, 199), (g * 2, 199 - int(h)), (90, 90, 90), 2)
x = int(t_otsu) * 2
cv2.line(plot, (x, 0), (x, 200), (0, 0, 255), 2)
cv2.putText(plot, f"Otsu cutoff = {int(t_otsu)}", (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 1)


def small(a):
    return cv2.resize(a, (500, int(a.shape[0] * 500 / a.shape[1])))


grid = np.vstack([
    np.hstack([small(gray), small(fixed)]),
    np.hstack([small(otsu), small(otsu_blur)]),
])

out = pathlib.Path("results")
out.mkdir(exist_ok=True)
cv2.imwrite(str(out / "02_threshold_grid.png"), grid)
cv2.imwrite(str(out / "02_histogram.png"), plot)

cv2.imshow("gray, fixed / otsu, blur+otsu", grid)
cv2.imshow("histogram", plot)
cv2.waitKey(0)
cv2.destroyAllWindows()