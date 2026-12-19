import cv2
import sys

image_path = sys.argv[1] if len(sys.argv) > 1 else "datasets/clean_particles.png"

image = cv2.imread(image_path)
if image is None:
    raise FileNotFoundError("Input image not found")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

blurred = cv2.GaussianBlur(gray, (5, 5), 0)

_, binary = cv2.threshold(
    blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
)

contours, _ = cv2.findContours(
    binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
)

contours = [c for c in contours if cv2.contourArea(c) > 50]
contours = sorted(contours, key=cv2.contourArea)

output = image.copy()

for i, contour in enumerate(contours, start=1):
    area = cv2.contourArea(contour)
    x, y, w, h = cv2.boundingRect(contour)

    cv2.drawContours(output, [contour], -1, (255, 0, 0), 2)
    cv2.rectangle(output, (x, y), (x + w - 1, y + h - 1), (0, 255, 0), 2)

    cv2.putText(
        output, f"P{i}", (x, y - 8),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2
    )

    print(f"Particle {i}: Area = {area:.2f} px^2")

print("Total particles detected:", len(contours))

cv2.imwrite("outputs/grayscale.png", gray)
cv2.imwrite("outputs/binary_mask.png", binary)
cv2.imwrite("outputs/detected_particles.png", output)