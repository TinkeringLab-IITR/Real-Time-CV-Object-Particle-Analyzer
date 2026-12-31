"""Measure a video or a live camera: look at a frame now and then, and add up the particles.

One photo shows perhaps 50 particles, too few for a reliable D10 or D90. A video of the sample
moving under the microscope shows hundreds.

The danger is counting the same particle many times. A frame that still shows what the last counted
one showed is therefore skipped (`same_view`).
"""

import time
from collections.abc import Iterator
from dataclasses import dataclass, field

import cv2
import numpy as np

from particle_analyzer.analysis import Analysis
from particle_analyzer.distribution import Weighting, percentile
from particle_analyzer.measurement import Measurement
from particle_analyzer.preprocessing import to_grayscale

USUAL_FRAMES_PER_SECOND = 25.0  # if a video file doesn't say
THUMBNAIL_PIXELS = 160  # enough to recognise a view, and quick to compare
SAME_VIEW = 0.9  # chosen with scripts/compare_views.py


@dataclass(frozen=True)
class Frame:
    seconds: float  # since the start
    image: np.ndarray  # grey, 0 to 255


def video_frames(path: str, every_seconds: float) -> Iterator[Frame]:
    """One frame every `every_seconds` of a video file."""
    video = _open(path, "This file can't be read as a video. Try MP4, MOV or AVI")
    try:
        fps = video.get(cv2.CAP_PROP_FPS)
        if not 0 < fps < 1000:  # missing or nonsense
            fps = USUAL_FRAMES_PER_SECOND
        step = max(1, round(every_seconds * fps))
        index = 0
        # Go through all frames instead of jumping: most videos store only what changed since the
        # frame before, so jumping is inexact. grab() is the quick half of reading a frame, and
        # retrieve() the slow half, which is only needed for the frames we want.
        while video.grab():
            if index % step == 0:
                ok, image = video.retrieve()
                if ok:
                    yield Frame(index / fps, to_grayscale(image))
            index += 1
    finally:
        video.release()  # also when the loop outside stops early


def camera_frames(number: int, every_seconds: float) -> Iterator[Frame]:
    """One frame every `every_seconds` from a camera on this computer, until somebody stops.

    0 is the first camera. Most USB microscopes show up as an ordinary camera.
    """
    camera = _open(number, "No camera found on the computer that runs this app")
    try:
        start = time.monotonic()
        due = 0.0
        while True:
            # Read all the time and throw most away. A camera keeps the last few frames waiting, so
            # after a pause we would get old ones.
            ok, image = camera.read()
            if not ok:
                return  # unplugged
            seconds = time.monotonic() - start
            if seconds >= due:
                yield Frame(seconds, to_grayscale(image))
                due = seconds + every_seconds
    finally:
        camera.release()


def _open(source: str | int, message: str) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        capture.release()
        raise ValueError(message)
    return capture


@dataclass(frozen=True)
class CountedFrame:
    """Only the measurements. The label image of one HD frame is 8 MB, too much to keep for each."""

    seconds: float
    particles: list[Measurement]


@dataclass
class RunningDistribution:
    """All particles so far. Sizes are in pixels, like everywhere before the calibration."""

    skip_same_view: bool = True
    seen: int = 0  # frames looked at
    counted: list[CountedFrame] = field(default_factory=list)
    _last_view: np.ndarray | None = None

    def add(self, seconds: float, analysis: Analysis) -> bool:
        """Returns whether the frame was counted."""
        self.seen += 1
        if not analysis.particles:
            return False
        view = thumbnail(analysis.labels)
        if self.skip_same_view and self._last_view is not None:
            if same_view(self._last_view, view):
                return False
        self._last_view = view
        self.counted.append(CountedFrame(seconds, analysis.particles))
        return True

    @property
    def diameters(self) -> np.ndarray:
        sizes = [particle.diameter for frame in self.counted for particle in frame.particles]
        return np.array(sizes, dtype=float)

    def d50_so_far(self, weighting: Weighting) -> tuple[list[int], list[float]]:
        """After each counted frame: the number of particles, and D50 of all particles until then.

        When this stops moving, more frames would not change the result much.
        """
        diameters = self.diameters
        totals = np.cumsum([len(frame.particles) for frame in self.counted]).tolist()
        return totals, [percentile(diameters[:total], 50, weighting) for total in totals]


def thumbnail(labels: np.ndarray) -> np.ndarray:
    """A small picture of where the particles are. Unlike the photo, it ignores light and noise."""
    height, width = labels.shape
    scale = min(1.0, THUMBNAIL_PIXELS / max(height, width))
    size = (max(2, round(width * scale)), max(2, round(height * scale)))
    return cv2.resize((labels > 0).astype(np.float32), size, interpolation=cv2.INTER_AREA)


def view_similarity(old: np.ndarray, new: np.ndarray) -> float:
    """1 if a quarter of the new view can be found somewhere in the old one, near 0 if not.

    Cut the new view into four quarters and slide each one over the old view. That also works if
    the sample has moved: up to half a picture, one quarter is still completely in the old view.
    """
    if old.shape != new.shape:
        return 0.0
    height, width = new.shape
    best = 0.0
    for rows in (slice(0, height // 2), slice(height // 2, None)):
        for columns in (slice(0, width // 2), slice(width // 2, None)):
            quarter = new[rows, columns]
            if quarter.std() < 0.05:
                continue  # (almost) empty: that looks like any other empty place
            # For every position: the correlation between the quarter and what lies below it.
            scores = cv2.matchTemplate(old, quarter, cv2.TM_CCOEFF_NORMED)
            best = max(best, float(scores.max()))
    return best


def same_view(old: np.ndarray, new: np.ndarray) -> bool:
    return view_similarity(old, new) >= SAME_VIEW
