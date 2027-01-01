import cv2
import numpy as np
from pathlib import Path

out = Path("sample_images")
out.mkdir(exist_ok=True)
rng = np.random.default_rng(42)

# 1. Clean separated circular particles
img1 = np.full((600, 800), 240, dtype=np.uint8)
centers1 = [
    (100, 100, 28), (220, 110, 35), (370, 95, 22), (510, 115, 40), (680, 100, 30),
    (130, 260, 42), (290, 240, 26), (440, 270, 33), (610, 255, 20), (725, 280, 29),
    (95, 430, 24), (240, 450, 38), (390, 420, 31), (540, 460, 45), (690, 435, 27),
]
for x, y, r in centers1:
    cv2.circle(img1, (x, y), r, 60, -1)
cv2.imwrite(str(out / "01_clean_particles.png"), cv2.cvtColor(img1, cv2.COLOR_GRAY2BGR))

# 2. Overlapping particle clusters (for Watershed separation)
img2 = np.full((600, 800), 238, dtype=np.uint8)
clusters = [
    (180, 180, 45), (245, 190, 42), (210, 245, 38),
    (460, 170, 48), (528, 175, 46), (495, 232, 40), (562, 230, 36),
    (200, 430, 50), (268, 445, 44),
    (490, 420, 40), (545, 400, 35), (550, 460, 38), (430, 455, 32),
    (690, 160, 30), (695, 360, 34), (685, 500, 26),
]
for x, y, r in clusters:
    cv2.circle(img2, (x, y), r, 55, -1)
cv2.imwrite(str(out / "02_overlapping_particles.png"), cv2.cvtColor(img2, cv2.COLOR_GRAY2BGR))

# 3. Noisy particles with uneven lighting and tiny dust specks
grad_x = np.linspace(195, 245, 800, dtype=np.float32)
img3 = np.tile(grad_x, (600, 1)).astype(np.uint8)
for _ in range(18):
    x = int(rng.integers(60, 740))
    y = int(rng.integers(60, 540))
    r = int(rng.integers(18, 38))
    cv2.circle(img3, (x, y), r, 65, -1)
for _ in range(60):
    x = int(rng.integers(10, 790))
    y = int(rng.integers(10, 590))
    cv2.circle(img3, (x, y), int(rng.integers(1, 3)), 70, -1)
noise = rng.normal(0, 12, img3.shape).astype(np.float32)
img3 = np.clip(img3.astype(np.float32) + noise, 0, 255).astype(np.uint8)
cv2.imwrite(str(out / "03_noisy_particles.png"), cv2.cvtColor(img3, cv2.COLOR_GRAY2BGR))

# 4. Mixed sizes and elongated shapes (tests aspect ratio and PSD curve)
img4 = np.full((600, 800), 242, dtype=np.uint8)
ellipses = [
    ((120, 130), (50, 22), 25), ((280, 120), (20, 18), 0),
    ((430, 140), (60, 18), -30), ((630, 130), (35, 32), 10),
    ((140, 310), (14, 13), 0), ((300, 300), (45, 26), 60),
    ((490, 310), (28, 25), 0), ((660, 320), (55, 20), 15),
    ((150, 480), (40, 40), 0), ((340, 490), (62, 24), -12),
    ((540, 480), (18, 16), 0), ((690, 490), (30, 15), 75),
]
for center, axes, angle in ellipses:
    cv2.ellipse(img4, center, axes, angle, 0, 360, 58, -1)
cv2.imwrite(str(out / "04_mixed_shapes.png"), cv2.cvtColor(img4, cv2.COLOR_GRAY2BGR))

print("Created 4 sample images in sample_images/")