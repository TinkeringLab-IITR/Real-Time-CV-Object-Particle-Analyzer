"""Runs the real app without a browser, with Streamlit's own test tool."""

import json

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from particle_analyzer.synthetic import SyntheticSettings, make_image
from particle_analyzer.yolo import YoloBackend, YoloUnavailable
from ui import video_page
from ui.video_page import EXAMPLE_VIDEO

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


def test_very_small_particles_are_not_shown_as_zero(app):
    # As under an electron microscope: 2 nanometres per pixel.
    choose_scale(app, "I know the µm per pixel", **{"µm per pixel": 0.002})
    table = app.dataframe[0]
    assert 0 < table.value["Area (µm²)"].min() < 0.002  # was rounded to 0.001 before
    shown = json.loads(table.proto.columns)["Area (µm²)"]
    assert shown["type_config"]["format"] == "%.6g"


def test_a_scale_in_nanometres_is_shown_as_typed(app):
    choose_scale(app, "I know the µm per pixel", **{"µm per pixel": 0.00125})
    # The page shows the number in this format. With %.4f it was 0.0013, another scale.
    assert widget(app.number_input, "µm per pixel").proto.format % 0.00125 == "0.00125"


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


def test_the_volume_d90_gets_a_note(app):
    def notes():
        return [caption.value for caption in app.caption if "volume D90" in caption.value]

    assert not notes()  # weighed by number, the ± is right
    widget(app.radio, "Weigh by").set_value("volume").run()
    assert len(notes()) == 1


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


# --- Video and camera ---------------------------------------------------------------------------


def open_page(at, name, every=3.0):
    widget(at.radio, "What to measure").set_value(name).run()
    widget(at.number_input, "Look at a frame every (seconds)").set_value(every)
    return at.run()


def press(at, label):
    return widget(at.button, label).click().run()


def test_example_video_is_measured_when_started(app):
    open_page(app, "Video")
    assert not app.metric
    press(app, "Start")
    assert not app.exception and not app.error
    # 13 s of video. The sample stands still from 3 s to 6 s, so one of the two views is skipped.
    assert metric(app, "Frames looked at") == "5"
    assert metric(app, "Frames counted") == "4"
    assert int(metric(app, "Particles measured")) == len(app.dataframe[0].value) > 100
    assert "Time (s)" in app.dataframe[0].value.columns
    assert len(app.get("download_button")) == 2


def test_results_stay_when_the_scale_is_filled_in_afterwards(app):
    press(open_page(app, "Video"), "Start")
    in_pixels = number_in(metric(app, "D50"))
    choose_scale(app, "I know the µm per pixel", **{"µm per pixel": 0.5})
    assert not app.exception
    assert number_in(metric(app, "D50")) == pytest.approx(in_pixels / 2, rel=0.01)


def test_says_so_when_the_result_belongs_to_other_settings(app):
    press(open_page(app, "Video"), "Start")
    choose_scale(app, "I know the µm per pixel", **{"µm per pixel": 0.5})
    assert not app.info  # the scale is used at once, without measuring again
    widget(app.number_input, "Ignore particles smaller than (pixels)").set_value(25).run()
    assert "have changed since" in app.info[0].value
    before = int(metric(app, "Particles measured"))
    press(app, "Start")
    assert not app.info
    assert int(metric(app, "Particles measured")) < before


def test_stop_keeps_what_was_counted(app):
    press(open_page(app, "Video"), "Start")
    before = metric(app, "Particles measured")
    press(app, "Stop")
    assert metric(app, "Particles measured") == before


def upload_video(at, data, name="clip.mp4"):
    return at.file_uploader[0].set_value((name, data, "video/mp4")).run()


def test_results_belong_to_one_video_and_not_to_its_name(app):
    open_page(app, "Video")
    widget(app.radio, "Video").set_value("My own video").run()
    upload_video(app, EXAMPLE_VIDEO.read_bytes())
    press(app, "Start")
    assert int(metric(app, "Particles measured")) > 100
    upload_video(app, b"another video with the same name")
    assert not app.metric


@pytest.mark.parametrize(("most", "stopped"), [(4, True), (5, False)])
def test_says_so_when_a_video_is_too_long(app, monkeypatch, most, stopped):
    monkeypatch.setattr(video_page, "MOST_FRAMES", most)
    press(open_page(app, "Video"), "Start")  # five frames
    assert not app.exception
    assert metric(app, "Frames looked at") == str(most)
    assert [f"Stopped after {most} frames" in w.value for w in app.warning] == [True] * stopped


def test_file_that_is_no_video_gets_a_message(app):
    open_page(app, "Video")
    widget(app.radio, "Video").set_value("My own video").run()
    assert "Upload a video" in app.info[0].value
    app.file_uploader[0].set_value(("clip.mp4", b"not a video", "video/mp4")).run()
    press(app, "Start")
    assert not app.exception
    assert "can't be read as a video" in app.error[0].value


def test_video_without_a_single_picture_gets_a_message(app, monkeypatch):
    monkeypatch.setattr(video_page, "video_frames", lambda path, every: (f for f in ()))
    press(open_page(app, "Video"), "Start")
    assert not app.exception
    assert "No picture could be read from this video" in app.error[0].value


class PretendCamera:
    """So that the tests never switch on a real camera. Shows one picture, then is unplugged."""

    def __init__(self, pictures):
        self.pictures = pictures

    def isOpened(self):
        return bool(self.pictures)

    def read(self):
        return (True, self.pictures.pop()) if self.pictures else (False, None)

    def release(self):
        pass


def test_camera_is_measured(app, monkeypatch):
    photo = make_image(SyntheticSettings(particle_count=12), seed=3).image
    monkeypatch.setattr(cv2, "VideoCapture", lambda number: PretendCamera([photo]))
    press(open_page(app, "Live camera"), "Start")
    assert not app.exception
    assert metric(app, "Particles measured") == "12"


def test_no_camera_gets_a_message(app, monkeypatch):
    monkeypatch.setattr(cv2, "VideoCapture", lambda number: PretendCamera([]))
    press(open_page(app, "Live camera"), "Start")
    assert not app.exception
    assert "No camera found" in app.error[0].value


# --- Difficult photos -----------------------------------------------------------------------------


def test_dark_particles_need_the_tick_for_yolo(app):
    widget(app.radio, "How to find the particles").set_value("YOLOv8-seg").run()
    before = int(metric(app, "Particles measured"))
    widget(app.checkbox, "The particles are darker than the background").check().run()
    assert not app.exception
    assert int(metric(app, "Particles measured")) > 1.5 * before


def test_tiny_particles_are_a_warning(app):
    tiny = SyntheticSettings(particle_count=80, median_diameter=8)
    upload(app, make_image(tiny, seed=0).image)
    assert "less than 10 pixels" in app.warning[0].value


def test_photo_through_an_eyepiece(app):
    photo = make_image(SyntheticSettings(uneven_light=0.3)).image
    view = cv2.circle(np.zeros_like(photo), (320, 240), 225, 255, cv2.FILLED)
    upload(app, np.where(view > 0, photo, 0).astype(np.uint8))
    # The automatic way takes the bright, round view for one large particle, and the page says so.
    assert "more than a quarter" in app.warning[0].value
    app.selectbox[0].set_value("Dark particles, bright background").run()
    assert not app.exception
    assert not any("more than a quarter" in warning.value for warning in app.warning)
    assert int(metric(app, "Particles measured")) > 10


def test_large_photo_keeps_its_own_pixels(app):
    small = make_image(SyntheticSettings(particle_count=12), seed=3).image
    upload(app, small)
    before = number_in(metric(app, "D50"))
    upload(app, cv2.resize(small, None, fx=5, fy=5, interpolation=cv2.INTER_CUBIC))
    assert not app.exception
    assert metric(app, "Particles measured") == "12"
    assert number_in(metric(app, "D50")) == pytest.approx(5 * before, rel=0.03)
