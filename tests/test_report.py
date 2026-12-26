"""The PDF is made, and then opened again with another program to see what is in it."""

import io
from dataclasses import replace
from datetime import datetime

import numpy as np
import pytest
from pypdf import PdfReader

from particle_analyzer.charts import size_text
from particle_analyzer.distribution import summarize
from particle_analyzer.report import Report, _ticks, make_pdf

SIZES = np.random.default_rng(1).lognormal(np.log(20), 0.4, 200)


@pytest.fixture()
def report():
    return Report(
        source="powder.png",
        picture=np.full((300, 400, 3), 120, dtype=np.uint8),
        sizes=SIZES,
        unit="µm",
        weighting="number",
        scale_uncertainty=0.01,
        counts={"Particles measured": 200, "Too small": 3},
        settings={"Method": "Classical", "Scale": "0.5 µm per pixel ± 1%"},
        created=datetime(2026, 12, 24, 17, 40),
    )


def squeeze(text: str) -> str:
    """Without spaces: a PDF stores positions of letters, so a program has to guess the spaces."""
    return "".join(text.split())


def read(pdf: bytes) -> tuple[PdfReader, str]:
    reader = PdfReader(io.BytesIO(pdf))
    return reader, squeeze(reader.pages[0].extract_text())


def test_is_one_a4_page(report):
    reader, _ = read(make_pdf(report))
    assert len(reader.pages) == 1
    width, height = reader.pages[0].mediabox[2:]
    assert (float(width) / 72 * 25.4, float(height) / 72 * 25.4) == pytest.approx((210, 297), abs=1)


def test_has_the_numbers_both_ways_and_the_settings(report):
    _, text = read(make_pdf(report))
    for weighting in ("number", "volume"):
        summary = summarize(SIZES, weighting)
        for value in (summary.d10, summary.d50, summary.d90):
            assert f"{size_text(value)}±" in text
        assert f"{summary.span:.2f}" in text
    for words in (
        "powder.png",
        "24 December 2026, 17:40",
        "Particles measured: 200",
        "Too small: 3",
        "Method: Classical",
        "Scale: 0.5 µm per pixel ± 1%",
    ):
        assert squeeze(words) in text


def test_the_charts_follow_the_chosen_weighting(report):
    assert "Shareofparticles(%)" in read(make_pdf(report))[1]
    assert "Shareofvolume(%)" in read(make_pdf(replace(report, weighting="volume")))[1]


def test_few_particles_are_mentioned(report):
    assert "Only12particles" in read(make_pdf(replace(report, sizes=SIZES[:12])))[1]
    assert "Only" not in read(make_pdf(report))[1]


def test_the_volume_d90_gets_a_note_until_there_are_enough_particles(report):
    assert "volumeD90islesscertain" in read(make_pdf(report))[1]
    many = np.resize(SIZES, 1000)
    assert "volumeD90islesscertain" not in read(make_pdf(replace(report, sizes=many)))[1]


@pytest.mark.parametrize("sizes", [[20.0], [5.0, 5.0], [0.001, 0.002], [1.0, 5000.0]])
def test_unusual_sizes(report, sizes):
    assert len(read(make_pdf(replace(report, sizes=np.array(sizes))))[0].pages) == 1


def test_file_name_with_dollar_signs_is_not_a_formula(report):
    assert r"$\broken$.png" in read(make_pdf(replace(report, source=r"$\broken$.png")))[1]


def test_large_photo_does_not_make_a_large_file(report):
    noise = np.random.default_rng(0).integers(0, 255, (3000, 4000, 3), dtype=np.uint8)
    assert len(make_pdf(replace(report, picture=noise))) < 8_000_000


@pytest.mark.parametrize(("smallest", "largest"), [(5, 30), (0.02, 0.05), (1, 5000), (19, 21)])
def test_axis_has_a_few_round_numbers(smallest, largest):
    ticks = _ticks(smallest, largest)
    assert 1 <= len(ticks) <= 5
    assert all(len(f"{tick:g}".strip("0.")) <= 2 for tick in ticks)
