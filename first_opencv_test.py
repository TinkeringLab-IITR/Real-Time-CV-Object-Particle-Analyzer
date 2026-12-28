import cv2
import numpy as np

# 1. Create a black image of size 600 x 400
image = np.zeros((400, 600, 3), dtype=np.uint8)

# 2. Create five white circular particles
cv2.circle(image, (100, 100), 30, (255, 255, 255), -1)
cv2.circle(image, (250, 150), 45, (255, 255, 255), -1)
cv2.circle(image, (400, 100), 25, (255, 255, 255), -1)
cv2.circle(image, (200, 300), 35, (255, 255, 255), -1)
cv2.circle(image, (450, 300), 50, (255, 255, 255), -1)
# Add an overlapping particle
cv2.circle(image, (290, 150), 35, (255, 255, 255), -1)

# 3. Convert the image into grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# 4. Apply thresholding
_, binary = cv2.threshold(
    gray, 127, 255, cv2.THRESH_BINARY
)

# 5. Detect contours
contours, _ = cv2.findContours(
    binary,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

# 6. Copy original image and draw contours
output = image.copy()
cv2.drawContours(output, contours, -1, (0, 255, 0), 2)

# 7. Count particles and calculate their areas
print("Number of particles detected:", len(contours))

for i, contour in enumerate(contours):

    # Calculate area
    area = cv2.contourArea(contour)

    # Calculate bounding rectangle
    x, y, w, h = cv2.boundingRect(contour)

    # Calculate equivalent diameter
    diameter = np.sqrt(4 * area / np.pi)

    # Calculate aspect ratio
    aspect_ratio = w / h

    print(f"\nParticle {i + 1}")
    print(f"Area: {area:.2f} px²")
    print(f"Width: {w} px")
    print(f"Height: {h} px")
    print(f"Equivalent Diameter: {diameter:.2f} px")
    print(f"Aspect Ratio: {aspect_ratio:.2f}")

    # Display particle number and diameter on image
    cv2.putText(
        output,
        f"P{i + 1}: {diameter:.1f}px",
        (x, y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 255),
        1
    )

# 8. Save the output
cv2.imwrite("detected_particles.png", output)

print("Output image saved successfully!")