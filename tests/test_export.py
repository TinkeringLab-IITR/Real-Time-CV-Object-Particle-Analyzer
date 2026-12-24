"""The table with every particle, on the page and as a CSV file."""

import io

import numpy as np
import pandas as pd
import pytest

from particle_analyzer.calibration import Calibration
from particle_analyzer.export import particle_table, to_csv
from particle_analyzer.measurement import measure_particles


@pytest.fixture()
def particles():
    labels = np.zeros((40, 60), dtype=np.int32)
    labels[5:15, 10:30] = 1  # 20 x 10 pixels
    labels[20:30, 40:50] = 3
    return measure_particles(labels)


def test_one_row_per_particle_in_pixels(particles):
    table = particle_table(particles, None)
    assert table["Particle"].tolist() == [1, 3]
    assert table["Area (px²)"].tolist() == [200, 100]
    assert table["Center x (px)"].tolist() == [19.5, 44.5]


def test_scale_changes_lengths_and_areas_but_not_positions_and_shape(particles):
    pixels = particle_table(particles, None)
    microns = particle_table(particles, Calibration(0.5))
    assert np.allclose(microns["Diameter (µm)"], pixels["Diameter (px)"] / 2)
    assert np.allclose(microns["Area (µm²)"], pixels["Area (px²)"] / 4)
    for same in ("Center x (px)", "Aspect ratio", "Circularity"):
        assert microns[same].equals(pixels[same])


def test_csv_can_be_read_back(particles):
    table = particle_table(particles, Calibration(0.5))
    again = pd.read_csv(io.BytesIO(to_csv(table)), encoding="utf-8-sig")
    assert again.columns.tolist() == table.columns.tolist()
    assert np.allclose(again, table, rtol=1e-5)


def test_csv_tells_excel_that_it_is_utf8(particles):
    assert to_csv(particle_table(particles, None)).startswith(b"\xef\xbb\xbf")


def test_tiny_sizes_keep_their_digits(particles):
    table = particle_table(particles, Calibration(1e-5))  # nanometres, seen in µm
    again = pd.read_csv(io.BytesIO(to_csv(table)), encoding="utf-8-sig")
    assert np.allclose(again["Diameter (µm)"], table["Diameter (µm)"], rtol=1e-5)


def test_no_particles_gives_only_the_header():
    assert to_csv(particle_table([], None)).count(b"\n") == 1
