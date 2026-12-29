"""The panel on the left: which method, which scale, which particles to ignore."""

from dataclasses import dataclass

import streamlit as st

from particle_analyzer.backends import CLASSICAL_PRESETS, Backend, ClassicalBackend
from particle_analyzer.calibration import Calibration
from particle_analyzer.yolo import YoloBackend

NO_SCALE = "Unknown: sizes in pixels"
KNOWN_SCALE = "I know the µm per pixel"
SCALE_BAR = "There is a scale bar in the photo"


@st.cache_resource(show_spinner="Loading the neural network…")
def load_yolo() -> YoloBackend:
    """cache_resource, not cache_data: all visitors share one loaded network, without copies."""
    return YoloBackend.load()


@dataclass(frozen=True)
class Method:
    """What was chosen in the panel. Only plain values, so that Streamlit can use it as a cache key.

    `preset` belongs to the classical way, `confidence` and `dark_particles` to the neural network.
    """

    name: str
    preset: str = ""
    confidence: float = 0.0
    dark_particles: bool = False

    def backend(self) -> Backend:
        """Raises YoloUnavailable if the neural network can't run here."""
        if self.name == ClassicalBackend.name:
            return CLASSICAL_PRESETS[self.preset]
        return YoloBackend(load_yolo().network, self.confidence, self.dark_particles)

    def describe(self) -> dict[str, str]:
        """For the report."""
        if self.name == ClassicalBackend.name:
            return {"Method": self.name, "Kind of photo": self.preset}
        return {
            "Method": self.name,
            "Confidence": f"{self.confidence:.2f}",
            "Particles": "darker than the background" if self.dark_particles else "bright",
        }


def choose_method() -> Method:
    name = st.sidebar.radio(
        "How to find the particles",
        [ClassicalBackend.name, YoloBackend.name],
        help="Classical: by brightness. Best when particles are clearly darker or brighter than "
        "the background. YOLOv8-seg: a neural network trained on SEM photos of metal powders.",
    )
    if name == ClassicalBackend.name:
        return Method(name, preset=st.sidebar.selectbox("Kind of photo", CLASSICAL_PRESETS))
    confidence = st.sidebar.slider(
        "Confidence",
        0.05,
        0.95,
        0.25,
        0.05,
        help="Lower finds more, but also more that isn't there.",
    )
    dark_particles = st.sidebar.checkbox(
        "The particles are darker than the background",
        help="The network learned from bright particles. With this, it looks at the negative of "
        "the photo. On our drawn test images it then finds about twice as many dark particles.",
    )
    return Method(name, confidence=confidence, dark_particles=dark_particles)


def choose_min_diameter() -> int:
    return st.sidebar.number_input(
        "Ignore particles smaller than (pixels)",
        min_value=0,
        value=5,
        help="Mostly dust and noise.",
    )


def choose_calibration() -> Calibration | None:
    """The scale of the photo, or None: then every size stays in pixels.

    The boxes start empty. A made-up default would give believable but wrong microns.
    """
    choice = st.sidebar.radio("Scale", [NO_SCALE, KNOWN_SCALE, SCALE_BAR], key="scale")
    if choice == NO_SCALE:
        return None
    try:
        if choice == KNOWN_SCALE:
            # %.6g shows six digits that matter. With four decimals, 0.00125 (an electron
            # microscope: 1.25 nanometres) would be shown as 0.0013.
            scale = st.sidebar.number_input(
                "µm per pixel", min_value=0.0, value=None, format="%.6g", placeholder="e.g. 0.5"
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


def scale_bar_chosen() -> bool:
    return st.session_state["scale"] == SCALE_BAR
