"""Runs the real app without a browser, with Streamlit's own test tool."""

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from particle_analyzer.synthetic import SyntheticSettings, make_image
from particle_analyzer.yolo import YoloBackend, YoloUnavailable

OWN_PHOTO = "My own photo"


@pytest.fixture()
def app():
    at = AppTest.from_file("../app.py", default_timeout=60).run()
    assert not at.exception
    return at


def widget(widgets, label):
    return next(w for w in widgets if w.label == label)


def metric(at, label):
    return widget(at.metric, label).value


def upload(at, image, name="photo.png"):
    widget(at.radio, "Photo").set_value(OWN_PHOTO).run()
    data = image if isinstance(image, bytes) else cv2.imencode(".png", image)[1].tobytes()
    return at.file_uploader[0].set_value((name, data, "image/png")).run()


def test_opens_with_an_example_that_works(app):
    assert int(metric(app, "Particles measured")) >= 65  # 70 were drawn
    assert not app.error and not app.warning


def test_uploaded_photo_is_measured(app):
    upload(app, make_image(SyntheticSettings(particle_count=12), seed=3).image)
    assert not app.exception
    assert metric(app, "Particles measured") == "12"
    assert len(app.dataframe[0].value) == 12


def test_asks_for_a_photo_before_there_is_one(app):
    widget(app.radio, "Photo").set_value(OWN_PHOTO).run()
    assert "Upload a photo" in app.info[0].value
    assert not app.metric


def test_file_that_is_no_photo_gets_a_message_not_a_crash(app):
    upload(app, b"not a photo")
    assert not app.exception
    assert "can't be read" in app.error[0].value


def test_photo_without_particles_says_so(app):
    upload(app, np.full((200, 200), 180, dtype=np.uint8))
    assert not app.exception
    assert metric(app, "Particles measured") == "0"
    assert "No particles" in app.warning[0].value


def test_smallest_size_moves_particles_out_of_the_measurement(app):
    before = int(metric(app, "Particles measured"))
    widget(app.number_input, "Ignore particles smaller than (pixels)").set_value(30).run()
    left_out = int(metric(app, "Too small"))
    assert left_out > 0
    assert int(metric(app, "Particles measured")) == before - left_out


def test_choosing_the_wrong_kind_of_photo_changes_the_result(app):
    before = metric(app, "Particles measured")
    app.selectbox[0].set_value("Bright particles, dark background").run()
    assert not app.exception
    assert metric(app, "Particles measured") != before


def test_without_yolo_installed_the_app_explains_and_stays_usable(app, monkeypatch):
    def unavailable():
        raise YoloUnavailable("YOLO needs extra packages")

    monkeypatch.setattr(YoloBackend, "load", unavailable)
    method = "How to find the particles"
    widget(app.radio, method).set_value("YOLOv8-seg").run()
    assert not app.exception
    assert "extra packages" in app.error[0].value
    widget(app.radio, method).set_value("Classical").run()
    assert not app.error


def test_yolo_measures_the_sem_example(app):
    pytest.importorskip("ultralytics")
    widget(app.radio, "Photo").set_value("Example: metal powder (SEM)").run()
    widget(app.radio, "How to find the particles").set_value("YOLOv8-seg").run()
    assert not app.exception and not app.error
    assert int(metric(app, "Particles measured")) > 10


# --- Scale and size distribution ----------------------------------------------------------------


def number_in(text):
    return float(text.split()[0].replace(",", ""))


def choose_scale(at, choice, **boxes):
    widget(at.radio, "Scale").set_value(choice).run()
    for label, value in boxes.items():
        widget(at.number_input, label).set_value(value)
    return at.run()


def test_without_a_scale_everything_is_in_pixels(app):
    assert metric(app, "D50").endswith(" px")
    assert "Diameter (px)" in app.dataframe[0].value.columns


def test_known_scale_turns_pixels_into_microns(app):
    in_pixels, span = number_in(metric(app, "D50")), metric(app, "Span")
    choose_scale(app, "I know the µm per pixel", **{"µm per pixel": 0.5})
    assert not app.exception
    assert metric(app, "D50").endswith(" µm")
    assert number_in(metric(app, "D50")) == pytest.approx(in_pixels / 2, rel=0.01)
    assert metric(app, "Span") == span  # a ratio, so the scale doesn't matter
    assert "Diameter (µm)" in app.dataframe[0].value.columns


@pytest.mark.parametrize(("left", "right"), [(100, 300), (300, 100)])
def test_scale_bar_gives_the_scale(app, left, right):
    in_pixels = number_in(metric(app, "D50"))
    boxes = {"Length of the bar (µm)": 100, "Left end, x": left, "Right end, x": right}
    choose_scale(app, "There is a scale bar in the photo", **boxes)
    assert not app.exception
    assert number_in(metric(app, "D50")) == pytest.approx(in_pixels / 2, rel=0.01)


def test_half_filled_scale_stays_in_pixels_and_says_so(app):
    boxes = {"Length of the bar (µm)": 100, "Left end, x": 100}
    choose_scale(app, "There is a scale bar in the photo", **boxes)
    assert metric(app, "D50").endswith(" px")
    assert "until the scale is filled in" in app.sidebar.info[0].value


def test_impossible_scale_is_explained(app):
    boxes = {"Length of the bar (µm)": 100, "Left end, x": 100, "Right end, x": 100}
    choose_scale(app, "There is a scale bar in the photo", **boxes)
    assert not app.exception
    assert "positive length" in app.sidebar.error[0].value
    assert metric(app, "D50").endswith(" px")


def test_volume_gives_larger_sizes_than_number(app):
    by_number = number_in(metric(app, "D50"))
    widget(app.radio, "Weigh by").set_value("volume").run()
    assert number_in(metric(app, "D50")) > by_number


def test_few_particles_are_a_warning(app):
    upload(app, make_image(SyntheticSettings(particle_count=12), seed=3).image)
    assert "Only 12 particles" in app.warning[0].value


# --- Downloads ----------------------------------------------------------------------------------


def test_offers_the_table_and_the_report(app):
    labels = [button.label for button in app.get("download_button")]
    assert labels == ["Download every particle (CSV)", "Download the report (PDF)"]


def test_no_downloads_without_particles(app):
    upload(app, np.full((200, 200), 180, dtype=np.uint8))
    assert not app.get("download_button")
