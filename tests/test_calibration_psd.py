import numpy as np
import pandas as pd
import pytest
from src.calibration import scale_from_known_length, apply_calibration
from src.particle_distribution import psd_stats
import cv2
from src.calibration import detect_scale_bar
from src.calibration import parse_scale_text


def test_parse_scale_text():
    assert parse_scale_text("25 nm") == (25.0, "nm")
    assert parse_scale_text("200nm") == (200.0, "nm")
    assert parse_scale_text("0.5 µm") == (0.5, "um")
    assert parse_scale_text("(b)") is None


def test_detect_scale_bar():
    img = np.full((300, 400, 3), 200, np.uint8)
    cv2.circle(img, (100, 100), 30, (40, 40, 40), -1)           # a particle, not a bar
    cv2.rectangle(img, (250, 270), (349, 277), (0, 0, 0), -1)   # bar: 100 px wide
    length, box = detect_scale_bar(img)
    assert length == 100


def test_no_scale_bar():
    img = np.full((300, 400, 3), 200, np.uint8)
    assert detect_scale_bar(img) is None


def test_scale():
    assert abs(scale_from_known_length(200, 73) - 2.7397) < 1e-3


def test_scale_rejects_zero():
    with pytest.raises(ValueError):
        scale_from_known_length(200, 0)


def test_area_scales_with_square():
    df = pd.DataFrame({"area_px": [100], "ecd_px": [10], "major_axis_px": [10],
                       "minor_axis_px": [10], "perimeter_px": [30]})
    out = apply_calibration(df, 2.0, unit="nm")
    assert out.loc[0, "ecd_nm"] == 20       # length x 2
    assert out.loc[0, "area_nm2"] == 400    # area x 4


def test_psd_known_values():
    st = psd_stats(range(1, 101))           # sizes 1..100
    assert st["count"] == 100
    assert st["mean"] == 50.5
    assert st["D50"] == 50.5
    assert st["min"] == 1 and st["max"] == 100


def test_psd_empty():
    assert psd_stats([])["count"] == 0