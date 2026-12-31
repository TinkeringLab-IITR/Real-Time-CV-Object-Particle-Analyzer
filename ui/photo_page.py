"""Measure one photo."""

from pathlib import Path

import cv2
import numpy as np
import plotly.express as px
import streamlit as st

from particle_analyzer.analysis import Analysis, analyze, size_warnings
from particle_analyzer.backends import segment_photo, working_scale
from particle_analyzer.export import particle_table
from particle_analyzer.images import read_photo
from particle_analyzer.overlay import draw_overlay
from particle_analyzer.synthetic import SyntheticSettings, make_image
from particle_analyzer.yolo import YoloUnavailable
from ui.inputs import (
    Method,
    choose_calibration,
    choose_method,
    choose_min_diameter,
    scale_bar_chosen,
)
from ui.results import (
    count_particles,
    make_report,
    show_counts,
    show_distribution,
    show_table_and_downloads,
)

UPLOAD = "My own photo"
SYNTHETIC = "Example: drawn particles"
SEM = "Example: metal powder (SEM)"
SEM_PHOTO = Path(__file__).parent.parent / "samples" / "sem-powder.jpg"
SEM_CREDIT = (
    "Photo: particleSegmentation by particleResearch, Roboflow Universe, "
    "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)."
)


@st.cache_data(show_spinner=False)
def synthetic_photo() -> np.ndarray:
    scene = SyntheticSettings(particle_count=70, size_spread=0.35, min_gap=0, uneven_light=0.3)
    return make_image(scene, seed=1).image


@st.cache_resource(max_entries=3, ttl="1h", show_spinner="Finding particles…")
def measure(photo: np.ndarray, method: Method, min_diameter: int) -> tuple[Analysis, np.ndarray]:
    """The particles, and the photo with their outlines. The slow part of the page.

    Every click runs the page again. With the same three inputs, the saved answer is used.
    cache_resource hands out that answer itself, where cache_data would make a copy each time, about
    80 MB for a large photo. So nobody may change it. Only a few answers are kept, because the free
    server has little memory.
    """
    analysis = analyze(segment_photo(method.backend(), photo), min_diameter)
    return analysis, draw_overlay(photo, analysis)


def choose_photo() -> tuple[str, np.ndarray] | None:
    """The photo's name and the photo in grey, or None as long as there isn't one."""
    source = st.sidebar.radio("Photo", [SYNTHETIC, SEM, UPLOAD])
    if source == SYNTHETIC:
        return source, synthetic_photo()
    if source == SEM:
        st.sidebar.caption(SEM_CREDIT)
        return source, read_photo(SEM_PHOTO.read_bytes())

    upload = st.sidebar.file_uploader("Upload", type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"])
    if upload is None:
        st.info("Upload a photo in the panel on the left.")
        return None
    try:
        return upload.name, read_photo(upload.getvalue())
    except ValueError as error:
        st.error(str(error))
        return None


def show_overlay(photo: np.ndarray, picture: np.ndarray) -> None:
    found, original = st.tabs(["Particles found", "Original photo"])
    with found:
        st.image(picture, width="stretch")
        st.caption(
            "Blue outline: measured. Orange outline: left out, because the particle is cut off by "
            "the edge of the photo or too small."
        )
    original.image(photo, width="stretch")


def show_scale_bar_finder(photo: np.ndarray) -> None:
    """The photo as a chart, because a chart can zoom and shows the position of the mouse."""
    with st.expander("Find the ends of the scale bar", expanded=True):
        st.caption(
            "Drag over the scale bar to zoom in. Point at each end, and copy its x value into the "
            "panel on the left. Double-click to zoom out."
        )
        # JPEG, because a large photo as PNG can be over 100 MB to send to the browser.
        figure = px.imshow(cv2.cvtColor(photo, cv2.COLOR_GRAY2RGB), binary_format="jpg")
        figure.update_traces(hovertemplate="x: %{x}, y: %{y}<extra></extra>")
        figure.update_layout(margin={"l": 0, "r": 0, "t": 0, "b": 0}, height=500)
        st.plotly_chart(figure, key="scale-bar-finder")


def photo_page() -> None:
    chosen = choose_photo()
    if chosen is None:
        return
    source, photo = chosen
    method = choose_method()
    min_diameter = choose_min_diameter()
    try:
        analysis, picture = measure(photo, method, min_diameter)
    except YoloUnavailable as error:
        st.error(str(error))
        return
    calibration = choose_calibration()

    counts = count_particles(analysis)
    show_counts(counts)
    show_overlay(photo, picture)
    for warning in size_warnings(analysis, working_scale(photo.shape)):
        st.warning(warning)
    if scale_bar_chosen():
        show_scale_bar_finder(photo)
    if not analysis.particles:
        st.warning(
            "No particles to measure. Try another kind of photo or method in the left panel."
        )
        return
    sizes = calibration.length(analysis.diameters) if calibration else analysis.diameters
    weighting = show_distribution(sizes, calibration)
    settings = method.describe() | {"Smallest size measured": f"{min_diameter} pixels"}
    report = make_report(source, picture, sizes, calibration, weighting, counts, settings)
    show_table_and_downloads(particle_table(analysis.particles, calibration), report)
