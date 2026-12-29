"""Streamlit dashboard.   Run with:  streamlit run app.py"""
import os
import pathlib
import tempfile

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from particle_analyzer import Config, analyze
from particle_analyzer.measure import size_column, um_per_pixel
from particle_analyzer.plots import psd_figure
from particle_analyzer.psd import summarize
from particle_analyzer.report import particles_csv, summary_csv
from particle_analyzer.video import analyze_video

SAMPLES = pathlib.Path(__file__).parent / "samples"
UNIT_NAMES = {"px": "px", "um": "µm", "nm": "nm", "mm": "mm"}

st.set_page_config(page_title="Particle Size Analyzer", layout="wide")
st.title("Real-Time CV Object & Particle Size Analyzer")


@st.cache_data(show_spinner=False)
def run_analysis(img, settings):
    return analyze(img, Config(**settings))


@st.cache_data(show_spinner="Analysing video frames...")
def run_video(data, suffix, settings, n_frames):
    # OpenCV can only open videos from a file, so write the upload to a temporary one
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
    try:
        return analyze_video(tmp.name, Config(**settings), n_frames)
    finally:
        os.remove(tmp.name)


# ---------------------------------------------------------------- sidebar: all the controls
sb = st.sidebar
sb.header("Input")
source = sb.radio("Source", ["Sample image", "Upload image", "Upload video", "Camera snapshot"])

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

# ---------------------------------------------------------------- load and analyse
img, frames, video_table = None, None, None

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
elif source == "Upload video":
    file = st.file_uploader("Video", type=["mp4", "mov", "avi"])
    if file is None:
        st.info("Upload a short video. Evenly spaced frames from it are analysed.")
        st.stop()
    n_frames = st.slider("Frames to analyse", 3, 40, 12)
    try:
        frames, video_table = run_video(
            file.getvalue(), pathlib.Path(file.name).suffix, settings, n_frames
        )
    except IOError as err:
        st.error(str(err))
        st.stop()
    frame_numbers = [n for n, _ in frames]
    number = (
        st.select_slider("Frame to inspect", frame_numbers)
        if len(frame_numbers) > 1
        else frame_numbers[0]
    )
    result = dict(frames)[number]
else:
    if source == "Camera snapshot":
        file = st.camera_input("Take a picture")
    else:
        file = st.file_uploader("Image", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
    if file is None:
        st.info("Add a picture to begin, or switch to a sample image.")
        st.stop()
    img = cv2.imdecode(np.frombuffer(file.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        st.error("That file could not be read as an image.")
        st.stop()

if img is not None:
    result = run_analysis(img, settings)

segmented = cv2.cvtColor(result.overlay, cv2.COLOR_BGR2RGB)
if img is not None:
    left, right = st.columns(2)
    left.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Original", width="stretch")
    right.image(segmented, caption="Segmented", width="stretch")
else:
    st.image(segmented, caption="Segmented frame", width="stretch")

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

# ---------------------------------------------------------------- video only: change over time
if frames is not None and len(video_table):
    st.subheader("Across the video")
    trend = pd.DataFrame(
        [
            {
                "frame": n,
                "particles": len(r.table),
                "D50": np.median(r.table[size_column(r.cfg)]) if len(r.table) else None,
            }
            for n, r in frames
        ]
    ).set_index("frame")
    st.caption("Particle count per sampled frame")
    st.line_chart(trend["particles"])
    st.caption(f"Median diameter per sampled frame ({label})")
    st.line_chart(trend["D50"])
    st.caption(
        "All sampled frames together. A particle seen in several frames is counted once per frame."
    )
    st.plotly_chart(
        psd_figure(video_table[size_column(result.cfg)].to_numpy(), label, basis, bins),
        width="stretch",
        key="video_psd",
    )
    st.download_button(
        "Download all frames CSV",
        particles_csv(video_table),
        "video_particles.csv",
        "text/csv",
    )