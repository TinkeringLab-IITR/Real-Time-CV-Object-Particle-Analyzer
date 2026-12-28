"""Streamlit dashboard.   Run with:  streamlit run app.py"""
import pathlib

import cv2
import numpy as np
import streamlit as st

from particle_analyzer import Config, analyze
from particle_analyzer.measure import size_column, um_per_pixel
from particle_analyzer.plots import psd_figure
from particle_analyzer.psd import summarize
from particle_analyzer.report import particles_csv, summary_csv

SAMPLES = pathlib.Path(__file__).parent / "samples"
UNIT_NAMES = {"px": "px", "um": "µm", "nm": "nm", "mm": "mm"}

st.set_page_config(page_title="Particle Size Analyzer", layout="wide")
st.title("Real-Time CV Object & Particle Size Analyzer")


@st.cache_data(show_spinner=False)
def run_analysis(img, settings):
    return analyze(img, Config(**settings))


# ---------------------------------------------------------------- sidebar: all controls
sb = st.sidebar
sb.header("Input")
source = sb.radio("Source", ["Sample image", "Upload image"])

sb.header("Segmentation")
method = sb.selectbox(
    "Method",
    ["watershed", "contours"],
    help="watershed splits touching particles; contours does not",
)
threshold = sb.selectbox(
    "Threshold", ["otsu", "adaptive"], help="Use adaptive for uneven lighting"
)
polarity = sb.selectbox("Particle colour", ["auto", "dark", "light"])
split_ratio = sb.slider(
    "Cluster splitting", 0.30, 0.95, 0.65, 0.05, disabled=(method == "contours")
)
min_area = sb.slider("Minimum area (px)", 5, 1000, 30)
exclude_border = sb.checkbox("Ignore particles touching the border")

sb.header("Calibration")
unit = sb.selectbox("Unit", list(UNIT_NAMES), format_func=UNIT_NAMES.get)
um_per_px = 1.0
if unit != "px":
    known = sb.number_input(
        f"Scale bar length ({UNIT_NAMES[unit]})", min_value=0.001, value=100.0
    )
    pixels = sb.number_input("Scale bar spans (px)", min_value=1.0, value=200.0)
    um_per_px = um_per_pixel(known, pixels)
    sb.caption(f"1 px = {um_per_px:.4f} {UNIT_NAMES[unit]}")

sb.header("Distribution")
basis = sb.selectbox("Basis", ["number", "area", "volume"])
bins = sb.slider("Histogram bins", 5, 60, 20)

# ---------------------------------------------------------------- load image
if source == "Sample image":
    names = sorted(p.name for p in SAMPLES.glob("0*.png"))
    if not names:
        st.error("No samples found. Run: python samples/generate_samples.py")
        st.stop()
    chosen = st.selectbox("Sample", names)
    img = cv2.imread(str(SAMPLES / chosen))
    if img is None:
        st.error(f"Could not read sample image: {chosen}")
        st.stop()
else:
    file = st.file_uploader("Image", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
    if file is None:
        st.info("Upload an image, or switch to a sample image.")
        st.stop()
    img = cv2.imdecode(np.frombuffer(file.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        st.error("That file could not be read as an image.")
        st.stop()

# ---------------------------------------------------------------- analyse
settings = Config(
    method=method,
    threshold=threshold,
    polarity=polarity,
    split_ratio=split_ratio,
    min_area_px=min_area,
    exclude_border=exclude_border,
    um_per_px=um_per_px,
    unit=unit,
).to_dict()
result = run_analysis(img, settings)

seg_caption = f"Segmented ({len(result.table)} particles)"
if method == "watershed" and result.n_split and result.n_split > 0:
    seg_caption += f" — split {result.n_split} from {result.n_blobs} blobs"

left, right = st.columns(2)
left.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Original", width="stretch")
right.image(
    cv2.cvtColor(result.overlay, cv2.COLOR_BGR2RGB),
    caption=seg_caption,
    width="stretch",
)

if result.table.empty:
    st.warning(
        "No particles found. Try the adaptive threshold, another particle colour, "
        "or a smaller minimum area."
    )
    st.stop()

# ---------------------------------------------------------------- results
diameters = result.table[size_column(result.cfg)].to_numpy()
stats = summarize(diameters, basis)
label = UNIT_NAMES[unit]

cols = st.columns(5)
cols[0].metric("Particles", stats["count"])
cols[1].metric(f"D10 ({label})", f"{stats['D10']:.2f}")
cols[2].metric(f"D50 ({label})", f"{stats['D50']:.2f}")
cols[3].metric(f"D90 ({label})", f"{stats['D90']:.2f}")
cols[4].metric("Span", f"{stats['span']:.2f}")

st.plotly_chart(psd_figure(diameters, label, basis, bins), width="stretch")

st.subheader("Particles")
st.dataframe(result.table, width="stretch", hide_index=True)
a, b = st.columns(2)
a.download_button(
    "Download particle CSV", particles_csv(result.table), "particles.csv", "text/csv"
)
b.download_button(
    "Download summary CSV",
    summary_csv(result.table, result.cfg),
    "summary.csv",
    "text/csv",
)