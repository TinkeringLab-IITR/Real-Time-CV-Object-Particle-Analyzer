"""The app: upload a photo, choose how to find the particles, and see what was found.

    streamlit run app.py

Streamlit runs this whole file again, from top to bottom, every time somebody changes something on
the page. The slow steps are therefore cached: with the same photo and the same settings, the
saved answer is used.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from particle_analyzer.analysis import Analysis, analyze
from particle_analyzer.backends import CLASSICAL_PRESETS, ClassicalBackend
from particle_analyzer.images import read_photo
from particle_analyzer.overlay import draw_overlay
from particle_analyzer.synthetic import SyntheticSettings, make_image
from particle_analyzer.yolo import YoloBackend, YoloUnavailable

UPLOAD = "My own photo"
SYNTHETIC = "Example: drawn particles"
SEM = "Example: metal powder (SEM)"
SEM_PHOTO = Path(__file__).parent / "samples" / "sem-powder.jpg"
SEM_CREDIT = (
    "Photo: particleSegmentation by particleResearch, Roboflow Universe, "
    "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)."
)


# --- Slow steps, cached ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def synthetic_photo() -> np.ndarray:
    scene = SyntheticSettings(particle_count=70, size_spread=0.35, min_gap=0, uneven_light=0.3)
    return make_image(scene, seed=1).image


@st.cache_data(max_entries=10, show_spinner="Finding particles…")
def segment_classical(photo: np.ndarray, preset: str) -> np.ndarray:
    return CLASSICAL_PRESETS[preset].segment(photo)


@st.cache_resource(show_spinner="Loading the neural network…")
def load_yolo() -> YoloBackend:
    """cache_resource, not cache_data: all visitors share one loaded network, without copies."""
    return YoloBackend.load()


@st.cache_data(max_entries=10, show_spinner="Finding particles…")
def segment_yolo(photo: np.ndarray, confidence: float) -> np.ndarray:
    return YoloBackend(load_yolo().model, confidence).segment(photo)


# --- The parts of the page ------------------------------------------------------------------------


def choose_photo() -> np.ndarray | None:
    """The photo in grey, or None as long as there isn't one."""
    source = st.sidebar.radio("Photo", [SYNTHETIC, SEM, UPLOAD])
    if source == SYNTHETIC:
        return synthetic_photo()
    if source == SEM:
        st.sidebar.caption(SEM_CREDIT)
        return read_photo(SEM_PHOTO.read_bytes())

    upload = st.sidebar.file_uploader("Upload", type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"])
    if upload is None:
        st.info("Upload a photo in the panel on the left.")
        return None
    try:
        return read_photo(upload.getvalue())
    except ValueError as error:
        st.error(str(error))
        return None


def find_particles(photo: np.ndarray) -> np.ndarray | None:
    """The label image, from the method chosen in the panel. None if that method can't run here."""
    method = st.sidebar.radio(
        "How to find the particles",
        [ClassicalBackend.name, YoloBackend.name],
        help="Classical: by brightness. Best when particles are clearly darker or brighter than "
        "the background. YOLOv8-seg: a neural network trained on SEM photos of metal powders.",
    )
    if method == ClassicalBackend.name:
        return segment_classical(photo, st.sidebar.selectbox("Kind of photo", CLASSICAL_PRESETS))

    confidence = st.sidebar.slider(
        "Confidence",
        0.05,
        0.95,
        0.25,
        0.05,
        help="Lower finds more, but also more that isn't there.",
    )
    try:
        return segment_yolo(photo, confidence)
    except YoloUnavailable as error:
        st.error(str(error))
        return None


def show_overlay(photo: np.ndarray, analysis: Analysis) -> None:
    found, original = st.tabs(["Particles found", "Original photo"])
    with found:
        st.image(draw_overlay(photo, analysis), width="stretch")
        st.caption(
            "Blue outline: measured. Orange outline: left out, because the particle is cut off by "
            "the edge of the photo or too small."
        )
    original.image(photo, width="stretch")


def show_counts(analysis: Analysis) -> None:
    measured, cut_off, too_small = st.columns(3)
    measured.metric("Particles measured", len(analysis.particles))
    cut_off.metric("Cut off by the edge", analysis.cut_off_count)
    too_small.metric("Too small", analysis.too_small_count)


def show_table(analysis: Analysis) -> None:
    rows = [
        {
            "Particle": particle.label,
            "Diameter (px)": particle.diameter,
            "Length (px)": particle.length,
            "Width (px)": particle.width,
            "Aspect ratio": particle.aspect_ratio,
            "Circularity": particle.circularity,
        }
        for particle in analysis.particles
    ]
    with st.expander("Every particle"):
        st.dataframe(pd.DataFrame(rows).round(2), hide_index=True)


def main() -> None:
    st.set_page_config(page_title="Particle Size Analyzer", page_icon="🧪", layout="wide")
    st.title("Particle Size Analyzer")

    photo = choose_photo()
    if photo is None:
        return
    labels = find_particles(photo)
    if labels is None:
        return
    min_diameter = st.sidebar.number_input(
        "Ignore particles smaller than (pixels)",
        min_value=0,
        value=5,
        help="Mostly dust and noise.",
    )
    analysis = analyze(labels, min_diameter)

    show_counts(analysis)
    show_overlay(photo, analysis)
    if not analysis.particles:
        st.warning(
            "No particles to measure. Try another kind of photo or method in the left panel."
        )
        return
    show_table(analysis)


main()
