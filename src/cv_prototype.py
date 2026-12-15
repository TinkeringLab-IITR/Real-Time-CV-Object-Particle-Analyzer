import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt


#<======================= WEEK-1 =====================>


# make synthetic particles if no image is available
def make_synthetic_particles(count = 15, radius = 20, img_size = 500):
    img = np.zeros([img_size,img_size,3], dtype='uint8')
    for _ in range(count):
        x_cord = np.random.randint(radius, img_size - radius)
        y_cord = np.random.randint(radius, img_size - radius)
        cv.circle(img, [x_cord,y_cord], radius, [0,255,0], -1)
    return img

prototype = cv.imread('data/coins_example.webp')

if prototype is None: prototype = make_synthetic_particles(count=20, radius=20)

# various conversions of images with corresponding titles
prototype = cv.resize(prototype, [500,500])
gray = cv.cvtColor(prototype, cv.COLOR_BGR2GRAY)
blur = cv.GaussianBlur(gray, [5,5], 0)
_, thres = cv.threshold(blur, 100, 255, cv.THRESH_BINARY)

# morphology - dilation, erosion, open, close
kernel = np.ones((3, 3), np.uint8)
clean = cv.morphologyEx(thres, cv.MORPH_OPEN, kernel)

contours, _ = cv.findContours(clean, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

print(f"{len(contours)} Contours found!")

blank = np.zeros([500,500,3], dtype='uint8')
cv.drawContours(blank, contours, -1, (0,255,0), 1)

diameters = []
areas = []

# finding all areas of contours and diameters
# for indx in range(0, len(contours)):
#     cur_area = cv.contourArea(contours[indx])
#     if cur_area < 50 : continue

#     areas.append(cur_area)
#     diameters.append(2 * np.sqrt( cur_area / np.pi ))

#     x, y, w, h = cv.boundingRect(contours[indx])
#     cv.rectangle(blank, (x, y), (x + w, y + h), (0, 255, 0), 1)
#     cv.putText(blank, f"{int(cur_area)}",
#                 (x, y - 5),
#                 cv.FONT_HERSHEY_SIMPLEX,
#                 0.4, (255, 255, 255), 1)


#print(f"diameters : {diameters}")
# print(f"areas : {areas}")

# saving all the images
# fig, axes = plt.subplots(2, 3, figsize=(12, 8))
# axes[0, 0].imshow(cv.cvtColor(prototype, cv.COLOR_BGR2RGB))
# axes[0, 0].set_title("Original")
# axes[0, 1].imshow(gray, cmap="gray")
# axes[0, 1].set_title("Grayscale")
# axes[0, 2].imshow(blur, cmap="gray")
# axes[0, 2].set_title("Blurred")
# axes[1, 0].imshow(thres, cmap="gray")
# axes[1, 0].set_title("Threshold")
# axes[1, 1].imshow(cv.cvtColor(blank, cv.COLOR_BGR2RGB))
# axes[1, 1].set_title(f"Contours ({len(areas)})")
# axes[1, 2].axis("off")

# for ax in axes.flat:
#     ax.set_xticks([])
#     ax.set_yticks([])

# saving it in outputs
# plt.tight_layout()
# plt.savefig("outputs/week1_pipeline.png", dpi=150)

#displaying images
# cv.imshow('Original', prototype)
# cv.imshow('Gray', gray)
# cv.imshow('Binary', thres)
# cv.imshow('Contours', blank)


#<======================= WEEK-2 =====================>

fig, axes = plt.subplots(4, 1, figsize=(10, 12))

# 1. Distance Transform
dilated = cv.morphologyEx(clean, cv.MORPH_DILATE, kernel)
distTrans = cv.distanceTransform(dilated, cv.DIST_L2, 5)
axes[0].imshow(distTrans, cmap="jet")
axes[0].set_title("Distance Transform")

# 2. Thresholding and Identifying Components
_, distThresh = cv.threshold(distTrans, 15, 255, cv.THRESH_BINARY)
distThresh = np.uint8(distThresh)

_, labels = cv.connectedComponents(distThresh)
axes[1].imshow(labels, cmap="nipy_spectral")
axes[1].set_title("Connected Components (Markers)")

# 3. Watershedding
labels = np.int32(labels)
labels = cv.watershed(prototype, labels)
axes[2].imshow(labels)
axes[2].set_title("Watershed labels")

prototype[labels == -1] = [0, 0, 255]
axes[3].imshow(cv.cvtColor(prototype, cv.COLOR_BGR2RGB))
axes[3].set_title("Watershed Boundaries")

for ax in axes.flat:
    ax.set_xticks([])
    ax.set_yticks([])

plt.tight_layout()
plt.savefig("outputs/week2_watershed.png", dpi=150)
