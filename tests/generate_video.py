import cv2
import numpy as np
import math

width, height = 640, 480

writer = cv2.VideoWriter(
    "outputs/particle_sample.avi",
    cv2.VideoWriter_fourcc(*"MJPG"),
    12,
    (width, height)
)

if not writer.isOpened():
    raise RuntimeError("Could not create test video")

for frame_index in range(120):
    image = np.full((height, width, 3), 255, dtype=np.uint8)

    movement = int(40 * math.cos(frame_index * 0.08))

    particles = [
        (130, 110, 34),
        (295, 125, 42),
        (450, 140, 36),
        (190, 330, 50),
        (290 + movement, 330, 50)
    ]

    for x, y, radius in particles:
        cv2.circle(image, (x, y), radius, (30, 30, 30), -1)

    writer.write(image)

writer.release()

print("Test video generated successfully")