import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

prototype = cv.imread("data/coins_example.jpg")
prototype = cv.resize(prototype, (500, 500))

gray = cv.cvtColor(prototype, cv.COLOR_BGR2GRAY)
blur = cv.GaussianBlur(gray, (5, 5), 0)
_, thres = cv.threshold(blur, 100, 255, cv.THRESH_BINARY)

kernel = np.ones((3, 3), np.uint8)
clean = cv.morphologyEx(thres, cv.MORPH_OPEN, kernel)
dilated = cv.morphologyEx(clean, cv.MORPH_DILATE, kernel)

# 1. Distance Transform
distTrans = cv.distanceTransform(dilated, cv.DIST_L2, 5)

# 2. Thresholding and Identifying Components
_, distThresh = cv.threshold(distTrans, 15, 255, cv.THRESH_BINARY)
distThresh = np.uint8(distThresh)
_, labels = cv.connectedComponents(distThresh)

# 3. Watershedding
labels = np.int32(labels)
labels = cv.watershed(prototype, labels)
prototype[labels == -1] = [0, 0, 255]


def measure_particles(labels, min_area=50):
    rows = []
    for label_id in np.unique(labels):
        if label_id <= 0:
            continue
        mask = (labels == label_id).astype(np.uint8)
        area = int(np.sum(mask))
        if area < min_area:
            continue
        _, _, w, h = cv.boundingRect(mask)
        rows.append(
            {
                "particle_id": int(label_id),
                "area_px": area,
                "equiv_diameter_px": round(float(2 * np.sqrt(area / np.pi)), 2),
                "aspect_ratio": round(float(w / h), 2) if h > 0 else 0.0,
            }
        )
    return pd.DataFrame(rows)


df = measure_particles(labels)
print(df.to_string(index=False))

fig, axes = plt.subplots(3, 1, figsize=(10, 12))
axes[0].imshow(distTrans, cmap="jet")
axes[0].set_title("Distance Transform")
axes[1].imshow(labels, cmap="nipy_spectral")
axes[1].set_title("Connected Components (Markers)")
axes[2].imshow(cv.cvtColor(prototype, cv.COLOR_BGR2RGB))
axes[2].set_title("Watershed Boundaries")

for ax in axes.flat:
    ax.set_xticks([])
    ax.set_yticks([])

plt.tight_layout()
plt.savefig("outputs/week2_watershed.png", dpi=150)
