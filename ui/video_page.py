"""Measure a video file or a live camera, with results that grow while it runs."""

import tempfile
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from particle_analyzer.analysis import analyze
from particle_analyzer.backends import segment_photo
from particle_analyzer.calibration import Calibration
from particle_analyzer.charts import convergence_figure, distribution_figure
from particle_analyzer.export import particle_table
from particle_analyzer.overlay import draw_overlay
from particle_analyzer.video import Frame, RunningDistribution, camera_frames, video_frames
from particle_analyzer.yolo import YoloUnavailable
from ui.inputs import (
    Method,
    choose_calibration,
    choose_method,
    choose_min_diameter,
    scale_bar_chosen,
)
from ui.results import make_report, show_counts, show_distribution, show_table_and_downloads

EXAMPLE = "Example: moving sample"
UPLOAD = "My own video"
EXAMPLE_VIDEO = Path(__file__).parent.parent / "samples" / "moving-sample.mp4"

MOST_FRAMES = 500  # looked at in one run, so that a forgotten camera doesn't fill the memory


@dataclass
class Run:
    """One measurement, from Start to Stop. Kept between the reruns of the page."""

    source: str
    video_id: str  # two videos can have the same name, but not the same id
    settings: dict[str, str]  # as they were at the start, whatever is changed afterwards
    distribution: RunningDistribution
    picture: np.ndarray | None = None  # the last frame that was counted, for the report
    stopped_early: bool = False  # MOST_FRAMES were reached, and there were more


def video_page() -> None:
    source = st.sidebar.radio("Video", [EXAMPLE, UPLOAD])
    if source == EXAMPLE:
        name, video_id, data = EXAMPLE, EXAMPLE, EXAMPLE_VIDEO.read_bytes()
    else:
        upload = st.sidebar.file_uploader("Upload", type=["mp4", "mov", "avi", "mkv", "webm"])
        if upload is None:
            st.info("Upload a video in the panel on the left.")
            return
        name, video_id, data = upload.name, upload.file_id, upload.getvalue()

    def frames(every_seconds: float) -> Iterator[Frame]:
        # OpenCV can only read videos from a file, not from memory.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "video"
            path.write_bytes(data)
            # closing: let go of the file before the folder is deleted. Windows insists on it.
            with closing(video_frames(str(path), every_seconds)) as opened:
                yield from opened

    _measure("video", name, video_id, frames)


def camera_page() -> None:
    st.caption(
        "For a camera or USB microscope that is connected to the computer that runs this app. In "
        "the online version that is a server without a camera, so record a video there instead."
    )
    number = st.sidebar.number_input(
        "Camera number", min_value=0, max_value=9, value=0, help="0 is the first camera."
    )
    name = f"Camera {number}"
    _measure("camera", name, name, lambda every: camera_frames(number, every))


def _measure(page: str, source: str, video_id: str, frames) -> None:
    """The part that both pages share. `frames(every_seconds)` gives the frames one by one."""
    every_seconds = st.sidebar.number_input(
        "Look at a frame every (seconds)", min_value=0.1, value=0.5, step=0.1
    )
    skip = st.sidebar.checkbox(
        "Skip frames that show the same particles",
        value=True,
        help="Otherwise a sample that stands still is counted again and again. Switch it off if "
        "there are fewer than about 10 particles in view: then different places look alike.",
    )
    method = choose_method()
    min_diameter = choose_min_diameter()
    calibration = choose_calibration()
    if scale_bar_chosen():
        st.info("To find the ends of the scale bar, open one picture of it under Photo.")

    # Any click runs the page again, and that ends the loop below. So Stop needs no code of its own.
    start_column, stop_column, _ = st.columns([1, 1, 4])
    start = start_column.button("Start", type="primary", width="stretch")
    stop_column.button("Stop", width="stretch")

    settings = method.describe() | {
        "Smallest size measured": f"{min_diameter} pixels",
        "Frames": f"one every {every_seconds:g} s, "
        + ("repeated views skipped" if skip else "all counted"),
        "Picture": "the last frame that was counted",
    }
    if start:
        run = Run(
            source=source,
            video_id=video_id,
            settings=settings,
            distribution=RunningDistribution(skip_same_view=skip),
        )
        st.session_state[page] = run  # before the loop, so that Stop doesn't lose it
        try:
            _run(run, frames(every_seconds), method, min_diameter, calibration)
            if not run.distribution.seen:  # it could be opened, but held no picture
                raise ValueError(f"No picture could be read from this {page}")
        except (ValueError, YoloUnavailable) as error:
            st.error(str(error))

    run = st.session_state.get(page)
    if run is not None and run.video_id == video_id:
        if run.settings != settings:
            st.info(
                "The settings on the left have changed since this measurement. Press Start to "
                "measure again with the new ones."
            )
        _show_results(run, calibration)


def _run(
    run: Run,
    frames: Iterator[Frame],
    method: Method,
    min_diameter: float,
    calibration: Calibration | None,
) -> None:
    backend = method.backend()
    live = st.empty()  # one place on the page, whose content is replaced for every frame
    with closing(frames):  # also releases the camera when the page is run again
        for frame in frames:
            if run.distribution.seen >= MOST_FRAMES:
                run.stopped_early = True
                break
            analysis = analyze(segment_photo(backend, frame.image), min_diameter)
            counted = run.distribution.add(frame.seconds, analysis)
            picture = draw_overlay(frame.image, analysis)
            if counted:
                run.picture = picture
            _show_live(live, run, frame.seconds, picture, counted, calibration)
    live.empty()  # the full results come next


def _show_live(live, run: Run, seconds, picture, counted: bool, calibration) -> None:
    with live.container():
        left, right = st.columns(2)
        left.image(picture, width="stretch")
        left.caption(
            f"{seconds:.1f} s: " + ("counted" if counted else "skipped, nothing new in view")
        )
        sizes, unit = _scaled(run.distribution.diameters, calibration)
        right.metric("Particles so far", len(sizes))
        if len(sizes):
            # A chart needs a key of its own each time, because the old one is still being replaced.
            key = f"live-{run.distribution.seen}"
            right.plotly_chart(distribution_figure(sizes, "number", unit), key=key)


def _show_results(run: Run, calibration: Calibration | None) -> None:
    distribution = run.distribution
    counted = distribution.counted
    if run.stopped_early:
        st.warning(
            f"Stopped after {MOST_FRAMES} frames, the most for one run. What came after that is "
            "not in the result. To cover a longer time, look at a frame less often."
        )
    if not counted:
        if distribution.seen:
            st.warning("No particles to measure. Try another method in the left panel.")
        return
    counts = {
        "Particles measured": len(distribution.diameters),
        "Frames looked at": distribution.seen,
        "Frames counted": len(counted),
    }
    show_counts(counts)
    st.image(run.picture, caption="The last frame that was counted")
    sizes, unit = _scaled(distribution.diameters, calibration)
    weighting = show_distribution(sizes, calibration)

    if len(counted) > 1:
        st.subheader("Was the video long enough?")
        totals, d50 = distribution.d50_so_far(weighting)
        figure = convergence_figure(totals, _scaled(d50, calibration)[0], unit)
        st.plotly_chart(figure, key="convergence")
        st.caption("When the line stays level, more frames would not change D50 much.")

    tables = []
    for frame in counted:
        table = particle_table(frame.particles, calibration)
        table.insert(0, "Time (s)", round(frame.seconds, 2))
        tables.append(table)
    report = make_report(
        run.source, run.picture, sizes, calibration, weighting, counts, run.settings
    )
    show_table_and_downloads(pd.concat(tables, ignore_index=True), report)


def _scaled(pixels, calibration: Calibration | None):
    """Sizes in the unit to show, and its name."""
    return (calibration.length(pixels), "µm") if calibration else (pixels, "px")
