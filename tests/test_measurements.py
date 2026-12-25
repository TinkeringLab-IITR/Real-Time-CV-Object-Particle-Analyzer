import numpy as np
import cv2
from src.measurements import measure_particles


def test_circle():
    img = np.zeros((300, 300), dtype=np.int32)
    cv2.circle(img, (150, 150), 50, 2, -1)            # radius 50, label 2
    df = measure_particles(img)
    assert len(df) == 1
    assert abs(df.loc[0, "ecd_px"] - 100) < 2          # diameter about 100
    assert abs(df.loc[0, "aspect_ratio"] - 1) < 0.05   # round


def test_ellipse():
    img = np.zeros((300, 300), dtype=np.int32)
    cv2.ellipse(img, (150, 150), (60, 20), 0, 0, 360, 2, -1)   # 120 x 40
    df = measure_particles(img)
    assert abs(df.loc[0, "major_axis_px"] - 120) < 3
    assert abs(df.loc[0, "minor_axis_px"] - 40) < 3
    assert abs(df.loc[0, "aspect_ratio"] - 3) < 0.2


def test_background_ignored():
    img = np.ones((100, 100), dtype=np.int32)          # all background
    img[0, :] = -1                                     # a boundary line
    assert len(measure_particles(img)) == 0




def test_circularity():
    img = np.zeros((300, 300), dtype=np.int32)
    cv2.circle(img, (150, 150), 50, 2, -1)
    cv2.rectangle(img, (10, 10), (110, 30), 3, -1)        # long thin bar
    df = measure_particles(img).set_index("particle_id")
    assert df.loc[2, "circularity"] > 0.85                # circle: near 1
    assert df.loc[3, "circularity"] < 0.6                 # bar: much lower    