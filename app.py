import cv2
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import tempfile
import time
import os
from pathlib import Path

from src.segmentation import segment_particles, draw_preview
from src.measurements import measure_particles, calibration_from_reference
from src.particle_stats import calculate_statistics, cumulative_distribution
from src.visualization import create_overlay, size_colorbar
from src.reliability_lab import (
    flag_split_regions,
    render_reliability_lab,
    render_sensitivity
)


st.set_page_config(
    page_title="ParticleLens",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent


def analyze(image, method, min_area, seed_ratio, polarity, scale):
    start = time.perf_counter()

    contours, mask = segment_particles(
        image,
        method=method,
        min_area=min_area,
        seed_ratio=seed_ratio,
        polarity=polarity
    )

    measurements = measure_particles(contours, image.shape, scale)
    if method == "watershed":
        flag_split_regions(contours, mask, measurements)

    stats = calculate_statistics(measurements, scale is not None)
    stats = calculate_statistics(measurements, scale is not None)
    overlay = create_overlay(image, contours, measurements)

    return {
        "contours": contours,
        "mask": mask,
        "measurements": measurements,
        "stats": stats,
        "overlay": overlay,
        "time_ms": (time.perf_counter() - start) * 1000
    }


def make_charts(measurements, scale):
    key = "diameter_um" if scale is not None else "diameter_px"
    unit = "µm" if scale is not None else "px"

    diameters = [p[key] for p in measurements]

    histogram = go.Figure(
        go.Histogram(
            x=diameters,
            nbinsx=20,
            marker_color="#0891B2"
        )
    )

    histogram.update_layout(
        title="Particle Size Distribution",
        xaxis_title=f"Equivalent diameter ({unit})",
        yaxis_title="Particle count",
        height=350,
        template="plotly_white"
    )

    sizes, cumulative = cumulative_distribution(diameters)

    curve = go.Figure(
        go.Scatter(
            x=sizes,
            y=cumulative,
            mode="lines+markers",
            line_shape="hv",
            line=dict(color="#0F766E", width=3)
        )
    )

    curve.update_layout(
        title="Cumulative Size Distribution",
        xaxis_title=f"Equivalent diameter ({unit})",
        yaxis_title="Particles at or below size (%)",
        yaxis_range=[0, 105],
        height=350,
        template="plotly_white"
    )

    return histogram, curve


def render_results(image, result, scale, export=True):
    stats = result["stats"]
    measurements = result["measurements"]

    left, right = st.columns(2)

    with left:
        st.image(
            image,
            caption="Original image",
            channels="BGR",
            width="stretch"
        )

    with right:
        st.image(
            result["overlay"],
            caption="Particle measurement overlay",
            channels="BGR",
            width="stretch"
        )

        if measurements:
            st.image(size_colorbar(), channels="BGR", width=300)
            st.caption("Smaller → Larger particles | Red boundary = warning")

    if not stats:
        st.warning("No particles detected. Adjust the segmentation settings.")
        return

    unit = stats["unit"]

    a, b, c, d, e = st.columns(5)

    a.metric("Particle count", stats["count"])
    b.metric("Mean diameter", f"{stats['mean']:.2f} {unit}")
    c.metric("D10", f"{stats['d10']:.2f} {unit}")
    d.metric("D50", f"{stats['d50']:.2f} {unit}")
    e.metric("D90", f"{stats['d90']:.2f} {unit}")

    warning_count = sum(
        p["quality_warning"] != "No warnings"
        for p in measurements
    )

    st.caption(
        f"Processing time: {result['time_ms']:.1f} ms | "
        f"PSD span: {stats['span']:.3f} | "
        f"Flagged particles: {warning_count}"
    )

    st.subheader("Particle Size Distribution")

    histogram, curve = make_charts(measurements, scale)

    left, right = st.columns(2)

    left.plotly_chart(histogram, width="stretch")
    right.plotly_chart(curve, width="stretch")

    st.caption("Number-based distribution, not volume-weighted.")

    st.subheader("Particle Measurements")

    table = pd.DataFrame(measurements)

    if scale is None:
        table = table.drop(
            columns=["area_um2", "diameter_um", "perimeter_um"]
        )

    st.dataframe(
        table.round(3),
        width="stretch",
        hide_index=True
    )

    if export:
        st.download_button(
            "Download measurements CSV",
            data=table.to_csv(index=False),
            file_name="particle_measurements.csv",
            mime="text/csv",
            on_click="ignore"
        )


def compare_methods(image, settings):
    st.subheader("Segmentation Comparison")

    basic = analyze(image, "contours", **settings)
    watershed = analyze(image, "watershed", **settings)

    left, right = st.columns(2)

    left.image(
        draw_preview(image, basic["contours"], "Contours"),
        channels="BGR",
        width="stretch"
    )

    right.image(
        draw_preview(image, watershed["contours"], "Watershed"),
        channels="BGR",
        width="stretch"
    )

    comparison = pd.DataFrame([
        {
            "Algorithm": "Contours",
            "Particle count": len(basic["measurements"]),
            "Mean diameter": basic["stats"].get("mean"),
            "Processing time (ms)": basic["time_ms"]
        },
        {
            "Algorithm": "Watershed",
            "Particle count": len(watershed["measurements"]),
            "Mean diameter": watershed["stats"].get("mean"),
            "Processing time (ms)": watershed["time_ms"]
        }
    ])

    unit = "µm" if settings["scale"] is not None else "px"
    comparison = comparison.rename(
        columns={"Mean diameter": f"Mean diameter ({unit})"}
    )

    st.dataframe(comparison.round(3), hide_index=True, width="stretch")


def process_video(uploaded, method, settings, stride, max_samples):
    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=Path(uploaded.name).suffix
    ) as temporary_file:
        temporary_file.write(uploaded.getvalue())
        video_path = temporary_file.name

    capture = cv2.VideoCapture(video_path)

    progress = st.progress(0)
    live_image = st.empty()
    live_status = st.empty()
    live_chart = st.empty()

    rows = []
    frame_index = 0
    processed = 0
    last_frame = None
    last_result = None

    try:
        if not capture.isOpened():
            st.error("The video format could not be opened.")
            return

        fps = capture.get(cv2.CAP_PROP_FPS)

        while processed < max_samples:
            success, frame = capture.read()

            if not success:
                break

            current_index = frame_index
            frame_index += 1

            if current_index % stride != 0:
                continue

            result = analyze(frame, method, **settings)

            processed += 1
            last_frame = frame
            last_result = result

            for particle in result["measurements"]:
                rows.append({
                    "frame_index": current_index,
                    "timestamp_seconds": current_index / fps if fps > 0 else None,
                    **particle
                })

            live_image.image(
                result["overlay"],
                channels="BGR",
                width="stretch"
            )

            live_status.write(
                f"Frame {current_index} | "
                f"Particles: {len(result['measurements'])} | "
                f"Processing time: {result['time_ms']:.1f} ms"
            )

            histogram, _ = make_charts(
                result["measurements"],
                settings["scale"]
            )

            live_chart.plotly_chart(
                histogram,
                key=f"video_frame_{processed}",
                width="stretch"
            )

            progress.progress(processed / max_samples)

    finally:
        capture.release()
        os.unlink(video_path)

    progress.progress(1.0)

    if last_result is None:
        st.warning("No readable frames found.")
        return

    live_image.empty()
    live_chart.empty()
    live_status.empty()

    st.success(f"Processed {processed} sampled video frames.")

    st.subheader("Final Frame Analysis")

    render_results(
        last_frame,
        last_result,
        settings["scale"],
        export=False
    )

    if rows:
        video_table = pd.DataFrame(rows)

        st.download_button(
            "Download video measurements CSV",
            data=video_table.to_csv(index=False),
            file_name="video_particle_measurements.csv",
            mime="text/csv",
            on_click="ignore"
        )


st.title("ParticleLens")
st.caption("Real-Time Particle Size & Measurement Reliability Analyzer")

st.sidebar.header("Analysis Settings")

mode = st.sidebar.radio(
    "Analysis mode",
    ["Image Analysis", "Video Analysis", "Accuracy Lab"]
)

method = st.sidebar.selectbox(
    "Segmentation algorithm",
    ["watershed", "contours"]
)

polarity = st.sidebar.selectbox(
    "Particle polarity",
    ["dark", "light"]
)

min_area = st.sidebar.slider(
    "Minimum particle area (px²)",
    10, 1000, 50
)

seed_ratio = st.sidebar.slider(
    "Watershed seed threshold",
    0.40, 0.95, 0.75, 0.05
)

st.sidebar.header("Calibration")

calibration_mode = st.sidebar.radio(
    "Measurement units",
    ["Pixels", "Manual scale", "Reference calibration"]
)

scale = None

if calibration_mode == "Manual scale":
    scale = st.sidebar.number_input(
        "Microns per pixel",
        min_value=0.000001,
        value=1.0,
        format="%.6f"
    )

elif calibration_mode == "Reference calibration":
    length_um = st.sidebar.number_input(
        "Known reference length (µm)",
        min_value=0.001,
        value=100.0
    )

    length_px = st.sidebar.number_input(
        "Reference length (pixels)",
        min_value=0.001,
        value=200.0
    )

    scale = calibration_from_reference(length_um, length_px)

    st.sidebar.success(f"Scale: {scale:.6f} µm/px")

settings = {
    "min_area": min_area,
    "seed_ratio": seed_ratio,
    "polarity": polarity,
    "scale": scale
}


if mode == "Image Analysis":
    source = st.radio(
        "Select image source",
        ["Clean sample", "Overlapping sample", "Upload image"],
        horizontal=True
    )

    image = None

    if source == "Clean sample":
        image = cv2.imread(
            str(ROOT / "datasets" / "clean_particles.png")
        )

    elif source == "Overlapping sample":
        image = cv2.imread(
            str(ROOT / "datasets" / "overlapping_particles.png")
        )

    else:
        uploaded_image = st.file_uploader(
            "Upload a particle image",
            type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"]
        )

        if uploaded_image is not None:
            image = cv2.imdecode(
                np.frombuffer(uploaded_image.getvalue(), dtype=np.uint8),
                cv2.IMREAD_COLOR
            )

    if image is not None:
        result = analyze(image, method, **settings)

        render_results(image, result, scale)

        if st.checkbox("Compare Contours and Watershed"):
            compare_methods(image, settings)

        with st.expander("View binary segmentation mask"):
            st.image(result["mask"], width="stretch")

    elif source != "Upload image":
        st.error("Sample image not found.")

    else:
        st.info("Upload an image to begin analysis.")


elif mode == "Video Analysis":
    st.subheader("Video Particle Analysis")

    uploaded_video = st.file_uploader(
        "Upload a video",
        type=["mp4", "avi", "mov", "mkv"]
    )

    stride = st.slider("Analyze every Nth frame", 1, 30, 5)
    max_samples = st.slider("Maximum sampled frames", 10, 200, 60)

    st.caption(
        "Measurements are calculated independently for each sampled frame. "
        "Particle IDs are not tracked across frames."
    )

    if uploaded_video is not None:
        if st.button("Start video analysis", type="primary"):
            process_video(
                uploaded_video,
                method,
                settings,
                stride,
                max_samples
            )
else:
    render_reliability_lab(settings)           