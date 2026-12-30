import cv2
import numpy as np

image = np.full((600, 800, 3), 255, dtype=np.uint8)

particles = [
    (120, 130, 30),
    (300, 150, 45),
    (530, 130, 60),
    (220, 390, 75),
    (570, 400, 90)
]

for x, y, radius in particles:
    cv2.circle(image, (x, y), radius, (30, 30, 30), -1)

cv2.imwrite("datasets/clean_particles.png", image)

print("Sample image generated successfully!")
print("Ground truth particle count:", len(particles))