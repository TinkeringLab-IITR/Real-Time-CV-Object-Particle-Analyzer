"""Count objects, draw a bounding box and the pixel area on each."""
import pathlib
import sys

import cv2

path = sys.argv[1] if len(sys.argv) > 1 else "samples/01_separated.png"
min_area = int(sys.argv[2]) if len(sys.argv) > 2 else 100  # ignore blobs smaller than this (pixels)

img = cv2.imread(path)
if img is None:
    raise SystemExit(f"Could not read {path}")

# 1. image -> mask (the steps from sessions 2 and 4)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 0)
_, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)  # dark objects -> white
if cv2.countNonZero(mask) > mask.size / 2:  # objects should be the minority of the picture
    mask = cv2.bitwise_not(mask)
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

# 2. mask -> contours (one outline per white blob)
contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
print(f"{len(contours)} contours found, keeping those with area >= {min_area} px")

# 3. measure and draw
result = img.copy()
count = 0
for c in contours:
    area = cv2.contourArea(c)
    if area < min_area:
        continue
    count += 1
    x, y, w, h = cv2.boundingRect(c)
    cv2.rectangle(result, (x, y), (x + w, y + h), (0, 200, 0), 2)
    cv2.putText(
        result,
        f"{count}: {int(area)}px",
        (x, max(y - 5, 12)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 255),
        1,
        cv2.LINE_AA,
    )
    print(
        f"object {count:3d}  bbox=({x},{y},{w},{h})  area={area:.0f} px  "
        f"perimeter={cv2.arcLength(c, True):.0f} px"
    )

print(f"\nobjects counted: {count}")
cv2.putText(
    result,
    f"count = {count}",
    (10, 28),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.9,
    (255, 0, 0),
    2,
    cv2.LINE_AA,
)

out = pathlib.Path("results")
out.mkdir(exist_ok=True)
cv2.imwrite(str(out / "05_objects.png"), result)
cv2.imshow("objects", result)
cv2.waitKey(0)
cv2.destroyAllWindows()