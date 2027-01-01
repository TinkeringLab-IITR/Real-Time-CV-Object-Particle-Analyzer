import cv2
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import tempfile
import time
import os
from pathlib import Path

from src.segmentation import (
    segment_particles, draw_preview, METHOD_NAMES, infer_particle_polarity
)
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


def analyze(image, method, min_area, seed_ratio, polarity, scale,
            repair_mask=False, enhance_contrast=False,
            shape_profile="rounded", show_ids=True,
            threshold_method="otsu", adaptive_block_size=51,
            adaptive_offset=5, blur_sigma=0.0, peak_prominence=3.0,
            edge_sigma=2.5, edge_prominence=4.0, edge_quantile=0.9,
            edge_support=0.7):
    start = time.perf_counter()

    contours, mask, instances = segment_particles(

        image,
        method=method,
        min_area=min_area,
        seed_ratio=seed_ratio,
        polarity=polarity,
        repair_mask=repair_mask,
        enhance_contrast=enhance_contrast,
        threshold_method=threshold_method,
        adaptive_block_size=adaptive_block_size,
        adaptive_offset=adaptive_offset,
        blur_sigma=blur_sigma,
        peak_prominence=peak_prominence,
        edge_sigma=edge_sigma,
        edge_prominence=edge_prominence,
        edge_quantile=edge_quantile,
        edge_support=edge_support, return_instances=True
    )
    measurements = measure_particles(
        contours, image.shape, scale, shape_profile, instances=instances
    )
    if method in ("watershed", "peak_watershed"):
        flag_split_regions(contours, mask, measurements)

    stats = calculate_statistics(measurements, scale is not None)
    overlay = create_overlay(image, contours, measurements, show_ids, instances=instances)

    return {
        "contours": contours,
        "instances": instances,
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

    rows = []
    for pair in (("contours", "watershed"), ("peak_watershed", "edge_watershed")):
        for column, algorithm in zip(st.columns(2), pair):
            result = analyze(image, algorithm, **settings)
            label = METHOD_NAMES[algorithm]
            column.image(
                draw_preview(image, result["contours"], label),
                channels="BGR", width="stretch"
            )
            rows.append({
                "Algorithm": label,
                "Particle count": len(result["measurements"]),
                "Mean diameter": result["stats"].get("mean"),
                "Flagged regions": sum(
                    p["quality_warning"] != "No warnings" for p in result["measurements"]
                ),
                "Processing time (ms)": result["time_ms"]
            })

    unit = "µm" if settings["scale"] is not None else "px"
    comparison = pd.DataFrame(rows).rename(
        columns={"Mean diameter": f"Mean diameter ({unit})"}
    )
    st.dataframe(comparison.round(3), hide_index=True, width="stretch")
    st.caption(
        "The same image and applicable settings are used. Edge-based Watershed "
        "uses gradients instead of thresholding. Counts alone do not establish accuracy."
    )


def compare_thresholds(image, method, settings):
    st.subheader("Thresholding Comparison")

    rows = []
    left, right = st.columns(2)

    for column, threshold in zip((left, right), ("otsu", "adaptive")):
        result = analyze(
            image, method,
            **{**settings, "threshold_method": threshold}
        )

        label = "Otsu (global)" if threshold == "otsu" else "Adaptive Gaussian (local)"
        with column:
            st.image(result["mask"], caption=label, width="stretch")
            st.image(
                result["overlay"],
                caption=f"{label} detection overlay",
                channels="BGR",
                width="stretch"
            )

        rows.append({
            "Threshold method": label,
            "Detected regions": len(result["measurements"]),
            "D50": result["stats"].get("d50"),
            "Flagged regions": sum(
                p["quality_warning"] != "No warnings"
                for p in result["measurements"]
            ),
            "Foreground (%)": 100 * cv2.countNonZero(result["mask"]) / result["mask"].size,
            "Processing time (ms)": result["time_ms"]
        })

    unit = "µm" if settings["scale"] is not None else "px"
    table = pd.DataFrame(rows).rename(columns={"D50": f"D50 ({unit})"})
    st.dataframe(table.round(3), hide_index=True, width="stretch")
    st.caption(
        "Both methods use the same image region, segmentation algorithm "
        "and other settings. Counts alone do not measure accuracy."
    )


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
    ["watershed", "contours", "peak_watershed", "edge_watershed"],
    format_func=METHOD_NAMES.get,
    help="Use the four-method comparison to inspect different approaches. "
         "No single method is reliable for every image."
)

polarity = st.sidebar.selectbox(
    "Particle polarity",
    ["dark", "light", "auto"],
    disabled=method == "edge_watershed",
    help="Auto estimates polarity from the image border; use manual polarity "
         "if the border is not representative of the background."
)

threshold_method = st.sidebar.selectbox(
    "Threshold method",
    ["otsu", "adaptive"],
    format_func=lambda value: {
        "otsu": "Otsu (global)",
        "adaptive": "Adaptive Gaussian (local)"
    }[value],
    disabled=method == "edge_watershed",
    help="Adaptive thresholding may help with uneven illumination, but can fragment noisy or overlapping particles."
)

with st.sidebar.expander(
    "Adaptive threshold settings",
    expanded=threshold_method == "adaptive" and method != "edge_watershed"
):
    adaptive_block_size = st.slider(
        "Local window size (px)",
        15, 301, 51, 2,
        disabled=method == "edge_watershed",
        help="Choose an odd window larger than the typical particle width."
    )
    adaptive_offset = st.slider(
        "Minimum local contrast",
        1, 40, 5,
        disabled=method == "edge_watershed",
        help="Higher values suppress weak foreground regions and may miss faint particles."
    )

min_area = st.sidebar.number_input(
    "Minimum particle area (px²)",
    min_value=1,
    max_value=1000000,
    value=50,
    step=10
)

seed_ratio = st.sidebar.slider(
    "Watershed seed threshold",
    0.40, 0.95, 0.75, 0.05, disabled=method != "watershed"
)
repair_mask = st.sidebar.checkbox(
    "Repair hollow particle masks",
    value=method == "peak_watershed",
    key=f"repair_{method}",
    disabled=method == "edge_watershed",
    help="Fills enclosed holes and closes small boundary gaps in solid particles."
)

blur_sigma = st.sidebar.slider(
    "Threshold smoothing (sigma, px)",
    0.0, 8.0, 2.5 if method == "peak_watershed" else 0.0, 0.5,
    key=f"blur_{method}",
    disabled=method == "edge_watershed",
    help="0 retains the original 5×5 blur. Higher values suppress texture "
         "but can merge nearby particles or erase small ones."
)

with st.sidebar.expander("Local-peak Watershed settings", expanded=method == "peak_watershed"):
    peak_prominence = st.slider(
        "Local peak prominence (px)", 0.5, 12.0, 3.0, 0.5,
        help="Higher values reduce splitting caused by weak distance peaks."
    )

with st.sidebar.expander("Edge-based Watershed settings", expanded=method == "edge_watershed"):
    edge_sigma = st.slider("Edge smoothing (sigma, px)", 0.5, 8.0, 2.5, 0.5)
    edge_prominence = st.slider("Edge seed prominence (px)", 0.5, 12.0, 4.0, 0.5)
    edge_quantile = st.slider("Edge gradient quantile", 0.50, 0.98, 0.90, 0.01)
    edge_support = st.slider(
        "Minimum boundary support", 0.10, 1.0, 0.70, 0.05,
        help="Minimum fraction of a candidate's visible boundary near an image edge. "
             "Higher values reject more candidates, including weak true boundaries."
    )

if method == "edge_watershed":
    st.sidebar.caption(
        "This experimental mode ignores polarity, threshold method and mask repair. "
        "Best suited to dense, clearly outlined particles; may mistake background for particles."
    )

enhance_contrast = st.sidebar.checkbox(
    "Enhance image contrast",
    value=False,
    help="Applies CLAHE before thresholding. May also amplify noise."
)

shape_profile = st.sidebar.selectbox(
    "Expected particle shape",
    ["rounded", "rod-like / irregular"],
    help="Controls shape-related warnings only; all measurements are retained."
)

show_ids = st.sidebar.checkbox(
    "Show particle IDs",
    value=True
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
    "scale": scale,
    "repair_mask": repair_mask,
    "enhance_contrast": enhance_contrast,
    "shape_profile": shape_profile,
    "show_ids": show_ids,
    "threshold_method": threshold_method,
    "adaptive_block_size": adaptive_block_size,
    "adaptive_offset": adaptive_offset,
    "blur_sigma": blur_sigma,
    "peak_prominence": peak_prominence,
    "edge_sigma": edge_sigma,
    "edge_prominence": edge_prominence,
    "edge_quantile": edge_quantile,
    "edge_support": edge_support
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
        if st.checkbox("Analyze selected region (ROI)"):
            height, width = image.shape[:2]

            x0, x1 = st.slider(
                "Horizontal region (pixels)",
                0, width, (0, width),
                key=f"roi_x_{width}_{height}"
            )

            y0, y1 = st.slider(
                "Vertical region (pixels)",
                0, height, (0, height),
                key=f"roi_y_{width}_{height}"
            )

            if x1 - x0 < 5 or y1 - y0 < 5:
                st.warning("Please select a region at least 5 × 5 pixels.")
                st.stop()

            image = image[y0:y1, x0:x1].copy()
            st.caption(
                f"Selected region: x={x0}–{x1}, y={y0}–{y1} px. "
                "Coordinates and boundary warnings refer to this region."
            )

        result = analyze(image, method, **settings)

        if method != "edge_watershed" and polarity == "auto":
            st.caption(f"Estimated polarity: {infer_particle_polarity(image)}. Verify the overlay.")

        if method == "edge_watershed":
            st.warning(
                "Edge-based regions are candidates, not confirmed particles. "
                "Check for false background regions and split or merged particles."
            )

        if method != "edge_watershed" and cv2.countNonZero(result["mask"]) / result["mask"].size > 0.8:
            st.warning(
                "More than 80% of the analysis region is foreground. "
                "Check particle polarity or the selected region."
            )

        render_results(image, result, scale)

        if st.checkbox("Compare all four segmentation methods"):
            compare_methods(image, settings)

        if method != "edge_watershed" and st.checkbox("Compare Otsu and Adaptive Thresholding"):
            compare_thresholds(image, method, settings)

        with st.expander("View accepted edge regions" if method == "edge_watershed" else "View binary segmentation mask"):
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

    if method == "edge_watershed":
        st.warning("Edge-based analysis is experimental and can be slower; "
                   "review the detected regions before using measurements.")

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
