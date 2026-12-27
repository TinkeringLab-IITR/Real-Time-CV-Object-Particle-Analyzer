"""Clicks through docs/DEMO_SCRIPT.md, so that the numbers in it are the numbers on the page."""

from pathlib import Path

import pytest

from tests.test_app import app, choose_scale, metric, press, widget

__all__ = ["app"]  # the fixture that opens the app

SCRIPT = (Path(__file__).parent.parent / "docs" / "DEMO_SCRIPT.md").read_text(encoding="utf-8")
METHOD = "How to find the particles"


def assert_shown_and_written(app, label, value, written):
    """`value` is what the page must show, and `written` the words about it in the script."""
    assert metric(app, label) == value
    assert written in " ".join(SCRIPT.split())  # a line break counts as a space


def test_drawn_photo(app):
    assert_shown_and_written(app, "Particles measured", "70", "It found all 70")
    choose_scale(app, "I know the µm per pixel", **{"µm per pixel": 0.5})
    assert_shown_and_written(app, "D50", "15.1 µm", "D50 is 15.1 µm")
    widget(app.radio, "Weigh by").set_value("volume").run()
    assert_shown_and_written(app, "D50", "18.5 µm", "By volume, D50 is 18.5 µm")


def test_metal_powder_with_both_methods(app):
    widget(app.radio, "Photo").set_value("Example: metal powder (SEM)").run()
    assert_shown_and_written(app, "Particles measured", "85", "85 particles")
    assert_shown_and_written(app, "D50", "20.8 px", "a D50 of 20.8 pixels")
    widget(app.radio, METHOD).set_value("YOLOv8-seg").run()
    assert_shown_and_written(app, "Particles measured", "45", "It finds 45 particles")
    assert_shown_and_written(app, "D50", "101 px", "a D50 of 101 pixels")


@pytest.mark.parametrize(
    ("method", "particles", "written"),
    [
        ("Classical", "377", "377 is not the number of particles in the sample"),
        ("YOLOv8-seg", "238", "the drawn video gives 238 particles"),
    ],
)
def test_video(app, method, particles, written):
    widget(app.radio, METHOD).set_value(method).run()
    widget(app.radio, "What to measure").set_value("Video").run()
    assert widget(app.radio, METHOD).value == method  # the trap in the script: it stays
    press(app, "Start")
    assert_shown_and_written(app, "Particles measured", particles, written)
    if method == "Classical":
        assert_shown_and_written(app, "Frames looked at", "26", "It looked at 26 frames")
        assert_shown_and_written(app, "Frames counted", "9", "and counted 9")
