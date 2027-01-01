"""Sanity test: does the pipeline count known synthetic circles correctly?

Run from the project root:   python tests/test_synthetic.py
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from measure import measure_contours
from preprocess import preprocess
from segment import find_objects, watershed_split

# (x, y, radius) - some circles overlap on purpose
CIRCLES = [(100, 100, 30), (150, 100, 30), (350, 100, 35), (405, 110, 25),
           (600, 100, 28), (640, 130, 28), (610, 160, 28),
           (100, 350, 32), (300, 350, 20), (500, 350, 40),
           (200, 250, 25), (235, 265, 25)]


def make_image():
    img = np.full((500, 700, 3), 240, np.uint8)
    for x, y, r in CIRCLES:
        cv2.circle(img, (x, y), r, (40, 40, 40), -1)
    return cv2.GaussianBlur(img, (3, 3), 0)


def main():
    img = make_image()
    mask = preprocess(img)

    plain = find_objects(mask)
    split = watershed_split(img, mask)
    df = measure_contours(split)

    print(f"true circles      : {len(CIRCLES)}")
    print(f"contours method   : {len(plain)}  (touching circles merge, so fewer)")
    print(f"watershed method  : {len(split)}")

    assert len(split) == len(CIRCLES), "watershed should find every circle"
    assert len(plain) < len(CIRCLES), "plain contours should merge touching circles"

    true_d = sorted(2 * r for _, _, r in CIRCLES)
    meas_d = sorted(df["equiv_diameter_px"].tolist())
    worst = max(abs(t - m) for t, m in zip(true_d, meas_d))
    print(f"worst diameter error: {worst:.1f} px")
    assert worst < 4, "diameters should be within 4 px"
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
