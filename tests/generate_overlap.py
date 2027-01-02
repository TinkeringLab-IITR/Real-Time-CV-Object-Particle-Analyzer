import cv2
import numpy as np

image = np.full((600, 800, 3), 255, dtype=np.uint8)

particles = [
    (170, 150, 55),
    (250, 150, 55),
    (510, 170, 65),
    (610, 170, 65),
    (400, 410, 60)
]

for x, y, radius in particles:
    cv2.circle(image, (x, y), radius, (30, 30, 30), -1)

cv2.imwrite("datasets/overlapping_particles.png", image)

print("Overlapping particle image generated!")
print("Ground truth particle count:", len(particles))
