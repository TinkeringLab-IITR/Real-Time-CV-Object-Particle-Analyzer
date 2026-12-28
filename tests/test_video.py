"""Reading frames, and not counting the same particles twice."""

import weakref
from dataclasses import replace

import cv2
import numpy as np
import pytest

from particle_analyzer import video
from particle_analyzer.analysis import analyze
from particle_analyzer.charts import convergence_figure
from particle_analyzer.synthetic import SyntheticSettings, make_image
from particle_analyzer.video import (
    RunningDistribution,
    camera_frames,
    same_view,
    thumbnail,
    video_frames,
)

FPS = 10


@pytest.fixture()
def clip(tmp_path):
    """A 3-second video. Frame n has brightness 5 * n, so that frames can be told apart."""
    path = str(tmp_path / "clip.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), FPS, (64, 48))
    for number in range(3 * FPS):
        writer.write(np.full((48, 64, 3), 5 * number, dtype=np.uint8))
    writer.release()
    return path


def numbers(frames):
    return [round(frame.image.mean() / 5) for frame in frames]


# --- Reading ------------------------------------------------------------------------------------


def test_takes_a_frame_at_every_interval(clip):
    frames = list(video_frames(clip, every_seconds=0.5))
    assert [frame.seconds for frame in frames] == [0, 0.5, 1, 1.5, 2, 2.5]
    assert numbers(frames) == [0, 5, 10, 15, 20, 25]
    assert frames[0].image.shape == (48, 64)  # grey


def test_shorter_than_one_frame_means_every_frame(clip):
    assert numbers(video_frames(clip, every_seconds=0.001)) == list(range(30))


def test_file_that_is_no_video(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("not a video")
    with pytest.raises(ValueError, match="can't be read as a video"):
        next(video_frames(str(path), 1))


class PretendCamera:
    """Delivers a frame every 0.1 s on a pretend clock, and is unplugged after `frames`."""

    def __init__(self, frames, opened=True):
        self.now, self.left, self.opened, self.released = 0.0, frames, opened, False

    def isOpened(self):
        return self.opened

    def read(self):
        if self.left == 0:
            return False, None
        self.left -= 1
        self.now += 0.1
        return True, np.zeros((48, 64, 3), dtype=np.uint8)

    def release(self):
        self.released = True


@pytest.fixture()
def plug_in(monkeypatch):
    def _plug_in(camera):
        monkeypatch.setattr(video.cv2, "VideoCapture", lambda number: camera)
        monkeypatch.setattr(video.time, "monotonic", lambda: camera.now)
        return camera

    return _plug_in


def test_camera_gives_a_frame_now_and_then_until_it_is_unplugged(plug_in):
    camera = plug_in(PretendCamera(frames=35))
    seconds = [frame.seconds for frame in camera_frames(0, every_seconds=0.95)]
    assert seconds == pytest.approx([0.1, 1.1, 2.1, 3.1])
    assert camera.released


def test_camera_is_released_when_somebody_stops(plug_in):
    camera = plug_in(PretendCamera(frames=1000))
    frames = camera_frames(0, 1)
    next(frames)
    frames.close()
    assert camera.released


def test_no_camera(plug_in):
    plug_in(PretendCamera(frames=0, opened=False))
    with pytest.raises(ValueError, match="No camera"):
        next(camera_frames(0, 1))


# --- The same view again? -----------------------------------------------------------------------

SETTINGS = SyntheticSettings(size_spread=0.35, particle_count=40)
WIDTH = SETTINGS.image_width


@pytest.fixture(scope="module")
def strip():
    """A sample three views wide."""
    settings = replace(SETTINGS, image_width=3 * WIDTH, particle_count=120)
    return make_image(settings, seed=5).labels


def view(strip, left):
    return thumbnail(strip[:, left : left + WIDTH])


@pytest.mark.parametrize("moved", [0, 0.1, 0.3, 0.45])
def test_a_sample_that_moved_a_little_is_the_same_view(strip, moved):
    left = round(moved * WIDTH)
    assert same_view(view(strip, 0), view(strip, left))
    assert same_view(view(strip, left), view(strip, 0))  # moving back


@pytest.mark.parametrize("moved", [0.75, 1, 2])
def test_mostly_new_particles_are_a_new_view(strip, moved):
    assert not same_view(view(strip, 0), view(strip, round(moved * WIDTH)))


def test_empty_views_and_other_sizes_are_never_the_same():
    empty = np.zeros((120, 160), dtype=np.float32)
    assert not same_view(empty, empty)
    assert not same_view(empty, empty[:60])


# --- Adding up ----------------------------------------------------------------------------------


def test_standing_still_counts_once_and_moving_on_counts_again(strip):
    run = RunningDistribution()
    here, there = analyze(strip[:, :WIDTH]), analyze(strip[:, WIDTH : 2 * WIDTH])
    assert [run.add(second, here) for second in range(3)] == [True, False, False]
    assert run.add(3, there)
    assert (run.seen, len(run.counted)) == (4, 2)
    assert run.diameters.tolist() == [*here.diameters, *there.diameters]


def test_the_label_images_of_counted_frames_are_not_kept(strip):
    run = RunningDistribution(skip_same_view=False)
    analysis = analyze(strip[:, :WIDTH].copy())
    labels = weakref.ref(analysis.labels)
    run.add(0, analysis)
    del analysis
    assert labels() is None  # gone from memory
    assert len(run.diameters) > 0


def test_skipping_can_be_switched_off(strip):
    run = RunningDistribution(skip_same_view=False)
    here = analyze(strip[:, :WIDTH])
    assert run.add(0, here) and run.add(1, here)
    assert len(run.diameters) == 2 * len(here.particles)


def test_frames_without_particles_are_not_counted():
    run = RunningDistribution()
    assert not run.add(0, analyze(np.zeros((48, 64), dtype=np.int32)))
    assert (run.seen, len(run.counted), run.diameters.size) == (1, 0, 0)


def test_d50_so_far_ends_at_the_final_d50(strip):
    run = RunningDistribution()
    for second in range(3):
        run.add(second, analyze(strip[:, second * WIDTH : (second + 1) * WIDTH]))
    totals, d50 = run.d50_so_far("number")
    assert len(totals) == 3
    assert totals[-1] == len(run.diameters)
    assert d50[-1] == pytest.approx(np.median(run.diameters))
    line = convergence_figure(totals, d50, "px").data[0]
    assert (list(line.x), list(line.y)) == (totals, d50)
