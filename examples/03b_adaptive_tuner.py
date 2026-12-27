"""Optional - tune adaptive thresholding with sliders, q to quit."""
import sys

import cv2

path = sys.argv[1] if len(sys.argv) > 1 else "samples/test.jpg"
img = cv2.imread(path)
if img is None:
    raise SystemExit(f"Could not read {path}")

# shrink big photos so the window fits and the sliders stay responsive
s = 800 / img.shape[1]
if s < 1:
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
gray = cv2.GaussianBlur(gray, (5, 5), 0)

win = "adaptive tuner (q = quit)"
cv2.namedWindow(win)
cv2.createTrackbar("block size", win, 51, 301, lambda _: None)
cv2.createTrackbar("C", win, 5, 40, lambda _: None)

while True:
    # block size has to be odd and at least 3
    block = max(3, cv2.getTrackbarPos("block size", win) | 1)
    c = max(0, cv2.getTrackbarPos("C", win))

    mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, block, c)
    cv2.imshow(win, mask)

    # also stop if the window is closed with the X button
    if cv2.waitKey(30) & 0xFF == ord("q") or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
        break

print(f"final settings: block size = {block}, C = {c}")
cv2.destroyAllWindows()