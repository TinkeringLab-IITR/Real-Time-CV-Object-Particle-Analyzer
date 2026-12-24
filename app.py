"""The app: upload a photo, choose how to find the particles, and see what was found.

    streamlit run app.py

Streamlit runs this whole file again, from top to bottom, every time somebody changes something on
the page. The slow steps are therefore cached: with the same photo and the same settings, the
saved answer is used.
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import plotly.express as px
import streamlit as st

from particle_analyzer.analysis import Analysis, analyze
from particle_analyzer.backends import CLASSICAL_PRESETS, ClassicalBackend
from particle_analyzer.calibration import Calibration
from particle_analyzer.charts import distribution_figure, size_text
from particle_analyzer.distribution import (
    FEW_PARTICLES,
    Uncertainty,
    Weighting,
    percentile_uncertainty,
    summarize,
)
from particle_analyzer.export import particle_table, to_csv
from particle_analyzer.images import read_photo
from particle_analyzer.overlay import draw_overlay
from particle_analyzer.report import Report, make_pdf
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

NO_SCALE = "Unknown: sizes in pixels"
KNOWN_SCALE = "I know the µm per pixel"
SCALE_BAR = "There is a scale bar in the photo"
INDIA = timezone(timedelta(hours=5, minutes=30))  # servers run on UTC, the date is for people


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


def find_particles(photo: np.ndarray) -> tuple[np.ndarray, dict[str, str]] | None:
    """The label image, and the settings that gave it, for the report.

    None if the chosen method can't run here.
    """
    method = st.sidebar.radio(
        "How to find the particles",
        [ClassicalBackend.name, YoloBackend.name],
        help="Classical: by brightness. Best when particles are clearly darker or brighter than "
        "the background. YOLOv8-seg: a neural network trained on SEM photos of metal powders.",
    )
    if method == ClassicalBackend.name:
        preset = st.sidebar.selectbox("Kind of photo", CLASSICAL_PRESETS)
        return segment_classical(photo, preset), {"Method": method, "Kind of photo": preset}

    confidence = st.sidebar.slider(
        "Confidence",
        0.05,
        0.95,
        0.25,
        0.05,
        help="Lower finds more, but also more that isn't there.",
    )
    try:
        labels = segment_yolo(photo, confidence)
    except YoloUnavailable as error:
        st.error(str(error))
        return None
    return labels, {"Method": method, "Confidence": f"{confidence:.2f}"}


def show_overlay(photo: np.ndarray, analysis: Analysis) -> None:
    found, original = st.tabs(["Particles found", "Original photo"])
    with found:
        st.image(draw_overlay(photo, analysis), width="stretch")
        st.caption(
            "Blue outline: measured. Orange outline: left out, because the particle is cut off by "
            "the edge of the photo or too small."
        )
    original.image(photo, width="stretch")


def count_particles(analysis: Analysis) -> dict[str, int]:
    return {
        "Particles measured": len(analysis.particles),
        "Cut off by the edge": analysis.cut_off_count,
        "Too small": analysis.too_small_count,
    }


def show_counts(counts: dict[str, int]) -> None:
    for column, (name, count) in zip(st.columns(len(counts)), counts.items(), strict=True):
        column.metric(name, count)


def choose_calibration() -> Calibration | None:
    """The scale of the photo, or None: then every size stays in pixels.

    The boxes start empty. A made-up default would give believable but wrong microns.
    """
    choice = st.sidebar.radio("Scale", [NO_SCALE, KNOWN_SCALE, SCALE_BAR], key="scale")
    if choice == NO_SCALE:
        return None
    try:
        if choice == KNOWN_SCALE:
            scale = st.sidebar.number_input(
                "µm per pixel", min_value=0.0, value=None, format="%.4f", placeholder="e.g. 0.5"
            )
            percent = st.sidebar.number_input(
                "Uncertainty of the scale (%)", min_value=0.0, value=1.0, step=0.5
            )
            if scale is not None:
                return Calibration(scale, percent / 100)
        else:
            microns = st.sidebar.number_input(
                "Length of the bar (µm)", min_value=0.0, value=None, placeholder="e.g. 100"
            )
            left = st.sidebar.number_input("Left end, x", value=None, placeholder="pixels")
            right = st.sidebar.number_input("Right end, x", value=None, placeholder="pixels")
            end_error = st.sidebar.number_input(
                "Each end may be wrong by (pixels)", min_value=0.0, value=1.0, step=0.5
            )
            if None not in (microns, left, right):
                return Calibration.from_scale_bar(abs(right - left), microns, end_error)
    except ValueError as error:
        st.sidebar.error(str(error))
        return None
    st.sidebar.info("Sizes are in pixels until the scale is filled in.")
    return None


def show_scale_bar_finder(photo: np.ndarray) -> None:
    """The photo as a chart, because a chart can zoom and shows the position of the mouse."""
    with st.expander("Find the ends of the scale bar", expanded=True):
        st.caption(
            "Drag over the scale bar to zoom in. Point at each end, and copy its x value into the "
            "panel on the left. Double-click to zoom out."
        )
        figure = px.imshow(cv2.cvtColor(photo, cv2.COLOR_GRAY2RGB))
        figure.update_traces(hovertemplate="x: %{x}, y: %{y}<extra></extra>")
        figure.update_layout(margin={"l": 0, "r": 0, "t": 0, "b": 0}, height=500)
        st.plotly_chart(figure, key="scale-bar-finder")


@st.cache_data(max_entries=20, show_spinner=False)
def d_value_uncertainties(
    sizes: np.ndarray, weighting: str, scale_uncertainty: float
) -> dict[int, Uncertainty]:
    return {
        percent: percentile_uncertainty(sizes, percent, weighting, scale_uncertainty)
        for percent in (10, 50, 90)
    }


def show_distribution(sizes: np.ndarray, calibration: Calibration | None) -> Weighting:
    """Returns what was chosen under "Weigh by", so that the report shows the same charts."""
    unit = "µm" if calibration else "px"
    st.header("Size distribution")
    weighting = st.radio(
        "Weigh by",
        ["number", "volume"],
        horizontal=True,
        help="Number: every particle counts once. Volume: large particles count more, like their "
        "share of the material. Compare with laser diffraction results by volume.",
    )
    summary = summarize(sizes, weighting)
    scale_uncertainty = calibration.relative_uncertainty if calibration else 0.0
    uncertainties = d_value_uncertainties(sizes, weighting, scale_uncertainty)

    *d_columns, mean_column, span_column = st.columns(5)
    d_values = {10: summary.d10, 50: summary.d50, 90: summary.d90}
    for column, (percent, value) in zip(d_columns, d_values.items(), strict=True):
        column.metric(f"D{percent}", f"{size_text(value)} {unit}")
        column.caption(f"± {size_text(uncertainties[percent].total, 2)} {unit}")
    mean_column.metric("Mean", f"{size_text(summary.mean)} {unit}")
    span_column.metric(
        "Span", f"{summary.span:.2f}", help="(D90 - D10) / D50: how wide the distribution is."
    )
    st.plotly_chart(distribution_figure(sizes, weighting, unit), key="distribution")
    d50 = uncertainties[50]
    st.caption(
        f"± is one standard deviation. For D50, measuring only {summary.count} particles gives "
        f"± {size_text(d50.sampling, 2)} {unit}, and the scale ± {size_text(d50.scale, 2)} {unit}. "
        "Particles that were missed or outlined wrongly are not included, so check the picture."
    )
    if summary.count < FEW_PARTICLES:
        st.warning(f"Only {summary.count} particles. Measure more photos of the same sample.")
    return weighting


def describe_scale(calibration: Calibration | None) -> str:
    if calibration is None:
        return "unknown, so sizes are in pixels"
    percent = 100 * calibration.relative_uncertainty
    return f"{calibration.microns_per_pixel:.4g} µm per pixel ± {percent:.2g}%"


def show_table_and_downloads(analysis: Analysis, calibration: Calibration | None, report: Report):
    table = particle_table(analysis.particles, calibration)
    with st.expander("Every particle"):
        st.dataframe(table.round(3), hide_index=True)

    name = Path(report.source.removeprefix("Example: ")).stem  # "photo", without ".png"
    csv_column, pdf_column = st.columns(2)
    csv_column.download_button(
        "Download every particle (CSV)",
        to_csv(table),
        f"{name}-particles.csv",
        "text/csv",
        on_click="ignore",  # nothing on the page changes, so don't run it all again
        width="stretch",
    )
    pdf_column.download_button(
        "Download the report (PDF)",
        # A function, not the file: the PDF takes about a second, so it is only made on a click.
        lambda: make_pdf(report),
        f"{name}-report.pdf",
        "application/pdf",
        on_click="ignore",
        width="stretch",
    )


def main() -> None:
    st.set_page_config(page_title="Particle Size Analyzer", page_icon="🧪", layout="wide")
    st.title("Particle Size Analyzer")

    chosen = choose_photo()
    if chosen is None:
        return
    source, photo = chosen
    found = find_particles(photo)
    if found is None:
        return
    labels, settings = found
    min_diameter = st.sidebar.number_input(
        "Ignore particles smaller than (pixels)",
        min_value=0,
        value=5,
        help="Mostly dust and noise.",
    )
    analysis = analyze(labels, min_diameter)
    calibration = choose_calibration()

    counts = count_particles(analysis)
    show_counts(counts)
    show_overlay(photo, analysis)
    if st.session_state["scale"] == SCALE_BAR:
        show_scale_bar_finder(photo)
    if not analysis.particles:
        st.warning(
            "No particles to measure. Try another kind of photo or method in the left panel."
        )
        return
    sizes = calibration.length(analysis.diameters) if calibration else analysis.diameters
    weighting = show_distribution(sizes, calibration)
    settings["Smallest size measured"] = f"{min_diameter} pixels"
    settings["Scale"] = describe_scale(calibration)
    report = Report(
        source=source,
        picture=draw_overlay(photo, analysis),
        sizes=sizes,
        unit="µm" if calibration else "px",
        weighting=weighting,
        scale_uncertainty=calibration.relative_uncertainty if calibration else 0.0,
        counts=counts,
        settings=settings,
        created=datetime.now(INDIA),
    )
    show_table_and_downloads(analysis, calibration, report)


main()
