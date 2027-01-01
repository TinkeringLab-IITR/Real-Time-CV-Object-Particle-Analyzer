"""Interactive Streamlit dashboard for Real-Time Particle Size Analysis."""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analysis import (
    analyze_frame,
    build_psd_table,
    compute_psd_stats,
    load_model,
    resolve_weights_path,
)

APP_DIR = Path(__file__).resolve().parent
SAMPLE_DIR = APP_DIR / "sample_images"
DEFAULT_WEIGHTS = "weights/best.pt"

METHOD_OPTIONS = {
    "YOLOv8-seg (Fine-tuned)": "yolo",
    "OpenCV Watershed (Classical)": "watershed",
    "OpenCV Contours (Baseline)": "contours",
}

st.set_page_config(
    page_title="Particle Size Analyzer",
    page_icon="🔬",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading YOLOv8-seg model...")
def get_cached_model(weights_path: str):
    return load_model(weights_path)


def list_sample_images() -> list[Path]:
    if not SAMPLE_DIR.exists():
        return []
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    return sorted(p for p in SAMPLE_DIR.iterdir() if p.suffix.lower() in exts)


def build_psd_figure(
    df: pd.DataFrame,
    bins: int = 20,
    title: str = "Particle Size Distribution (PSD)",
) -> go.Figure:
    """Create a dual-axis histogram + cumulative passing % chart with D10/D50/D90."""
    stats = compute_psd_stats(df)
    vals = np.sort(df["diameter_um"].dropna().to_numpy(dtype=float))
    cdf = np.arange(1, len(vals) + 1) / len(vals) * 100.0

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=vals,
            nbinsx=int(bins),
            name="Count",
            marker_color="#2563eb",
            opacity=0.75,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=vals,
            y=cdf,
            name="Cumulative %",
            yaxis="y2",
            mode="lines",
            line=dict(color="#dc2626", width=2.5),
        )
    )

    for label, value, color in (
        ("D10", stats["d10_um"], "#0f766e"),
        ("D50", stats["d50_um"], "#111827"),
        ("D90", stats["d90_um"], "#b45309"),
    ):
        fig.add_vline(
            x=value,
            line_dash="dash",
            line_color=color,
            line_width=1.5,
            annotation_text=f"{label}: {value:.1f}",
            annotation_position="top",
        )

    fig.update_layout(
        title=title,
        xaxis_title="Equivalent Diameter (µm)",
        yaxis_title="Particle Count",
        yaxis2=dict(
            title="Cumulative Passing (%)",
            overlaying="y",
            side="right",
            range=[0, 100],
            showgrid=False,
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=60, b=40, l=40, r=50),
        height=400,
    )
    return fig


def build_shape_figure(df: pd.DataFrame) -> go.Figure:
    """Plot Circularity vs. Aspect Ratio scatter chart colored by diameter."""
    fig = go.Figure(
        data=go.Scatter(
            x=df["aspect_ratio"],
            y=df["circularity"],
            mode="markers",
            marker=dict(
                size=7,
                color=df["diameter_um"],
                colorscale="Viridis",
                showscale=True,
                colorbar=dict(title="Diam. (µm)"),
                opacity=0.8,
            ),
            text=[f"#{int(pid)} | {d:.1f} µm" for pid, d in zip(df["id"], df["diameter_um"])],
            hovertemplate="<b>%{text}</b><br>Aspect Ratio: %{x:.2f}<br>Circularity: %{y:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Particle Shape Distribution (Circularity vs. Aspect Ratio)",
        xaxis_title="Aspect Ratio (major / minor, rotated bbox)",
        yaxis_title="Circularity (1.0 = perfect circle)",
        yaxis=dict(range=[0, 1.05]),
        margin=dict(t=55, b=40, l=40, r=40),
        height=380,
    )
    return fig


def render_metrics_row(stats: dict[str, float]) -> None:
    cols = st.columns(6)
    cols[0].metric("Particles", f"{int(stats['count'])}")
    cols[1].metric("Mean (µm)", f"{stats['mean_um']:.2f}")
    cols[2].metric("D10 (µm)", f"{stats['d10_um']:.2f}")
    cols[3].metric("D50 Median (µm)", f"{stats['d50_um']:.2f}")
    cols[4].metric("D90 (µm)", f"{stats['d90_um']:.2f}")
    cols[5].metric("Span", f"{stats['span']:.2f}")


def render_results_section(
    df: pd.DataFrame,
    bins: int,
    csv_prefix: str,
    title: str = "Particle Size Distribution (PSD)",
) -> None:
    if df.empty:
        st.warning(
            "No particles passed the current filters. Try lowering the confidence "
            "threshold, reducing min area, or switching segmentation methods."
        )
        return

    stats = compute_psd_stats(df)
    render_metrics_row(stats)

    tab_psd, tab_shape, tab_table = st.tabs(
        ["📈 Size Distribution", "🔷 Shape Metrics", "📋 Measurements & Export"]
    )

    with tab_psd:
        st.plotly_chart(build_psd_figure(df, bins=bins, title=title), use_container_width=True)
        psd_table = build_psd_table(df, bins=bins)
        with st.expander("View binned PSD table"):
            st.dataframe(psd_table, use_container_width=True, hide_index=True)
            st.download_button(
                "Download PSD Summary CSV",
                psd_table.to_csv(index=False).encode("utf-8"),
                f"{csv_prefix}_psd_summary.csv",
                "text/csv",
                key=f"{csv_prefix}_psd_dl",
            )

    with tab_shape:
        c1, c2 = st.columns(2)
        c1.metric("Mean Aspect Ratio", f"{stats['mean_aspect_ratio']:.2f}")
        c2.metric("Mean Circularity", f"{stats['mean_circularity']:.3f}")
        st.plotly_chart(build_shape_figure(df), use_container_width=True)

    with tab_table:
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button(
            "Download Particle CSV",
            df.to_csv(index=False).encode("utf-8"),
            f"{csv_prefix}.csv",
            "text/csv",
            key=f"{csv_prefix}_csv_dl",
        )


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
st.title("🔬 Real-Time Particle Size Analyzer")
st.caption(
    "Segment overlapping particles with YOLOv8-seg or OpenCV, calibrate pixel-to-micron "
    "scale, inspect live size distributions, and export CSV reports."
)

st.sidebar.header("1. Segmentation Method")
method_label = st.sidebar.selectbox("Algorithm", list(METHOD_OPTIONS.keys()))
method = METHOD_OPTIONS[method_label]

model = None
method_kwargs: dict = {}

if method == "yolo":
    weights_input = st.sidebar.text_input("Weights (.pt)", DEFAULT_WEIGHTS)
    resolved = resolve_weights_path(weights_input)
    if resolved is None:
        st.sidebar.error(f"Weights not found at `{weights_input}`.")
        st.error(
            f"YOLOv8-seg weights not found at `{weights_input}`. "
            "Add your trained file to `weights/best.pt` or switch to OpenCV Contours / Watershed."
        )
        st.stop()
    model = get_cached_model(str(resolved))

    method_kwargs["conf"] = st.sidebar.slider("Confidence threshold", 0.05, 0.90, 0.25, 0.05)
    method_kwargs["iou"] = st.sidebar.slider("NMS IoU threshold", 0.10, 0.95, 0.70, 0.05)
    method_kwargs["imgsz"] = st.sidebar.select_slider(
        "Inference size (px)", options=[320, 480, 640, 800, 960, 1024], value=640
    )
    method_kwargs["max_det"] = int(
        st.sidebar.number_input("Max detections / frame", 100, 5000, 1000, step=100)
    )
else:
    use_otsu = st.sidebar.checkbox("Auto threshold (Otsu)", value=True)
    method_kwargs["use_otsu"] = use_otsu
    if not use_otsu:
        method_kwargs["manual_thresh"] = st.sidebar.slider("Threshold value", 0, 255, 127)
    method_kwargs["invert"] = st.sidebar.checkbox(
        "Dark particles on bright background", value=False
    )
    method_kwargs["morph_kernel"] = st.sidebar.slider("Morph kernel size", 1, 15, 3, step=2)
    method_kwargs["morph_iterations"] = st.sidebar.slider("Morph iterations", 0, 5, 2)
    method_kwargs["max_area_frac"] = st.sidebar.slider(
        "Max object area (% of image)", 1, 100, 50
    ) / 100.0
    if method == "watershed":
        method_kwargs["dist_ratio"] = st.sidebar.slider(
            "Watershed peak ratio", 0.10, 0.85, 0.40, 0.05,
            help="Higher values separate touching objects more aggressively.",
        )

st.sidebar.header("2. Calibration & Filters")
calib_mode = st.sidebar.radio(
    "Scale input", ["Direct (µm/px)", "Known length helper"], horizontal=True
)
if calib_mode == "Direct (µm/px)":
    microns_per_px = st.sidebar.number_input(
        "µm per pixel", min_value=0.0001, max_value=1000.0, value=0.5000, format="%.4f"
    )
else:
    known_um = st.sidebar.number_input("Known length (µm)", min_value=0.01, value=100.0)
    known_px = st.sidebar.number_input("Measured pixels (px)", min_value=0.1, value=200.0)
    microns_per_px = float(known_um / known_px)
    st.sidebar.info(f"Computed scale: **{microns_per_px:.4f} µm/px**")

min_area_px = float(
    st.sidebar.number_input("Min particle area (px²)", min_value=0, max_value=50000, value=25)
)
method_kwargs["min_area_px"] = min_area_px

st.sidebar.header("3. Display Options")
method_kwargs["fill_masks"] = st.sidebar.checkbox("Fill masks", value=True)
method_kwargs["show_labels"] = st.sidebar.checkbox("Show particle IDs", value=False)
hist_bins = st.sidebar.slider("Histogram bins", 5, 50, 20)

with st.sidebar.expander("Model notes & limitations"):
    st.markdown(
        "- Fine-tuned weights (`weights/best.pt`) were trained on asphalt concrete "
        "cross-section images (aggregate particles + mastic).\n"
        "- For non-asphalt microscopy or lab beads, try **OpenCV Watershed** or "
        "**OpenCV Contours**.\n"
        "- Video mode analyzes sampled frames independently (no cross-frame tracking, "
        "so slow particles may be counted multiple times)."
    )

# ---------------------------------------------------------------------------
# Main Input Mode
# ---------------------------------------------------------------------------
mode = st.radio(
    "Input source",
    ["Sample Image", "Upload Image", "Upload Video"],
    horizontal=True,
)

if mode == "Sample Image":
    samples = list_sample_images()
    if not samples:
        st.info("No built-in sample images found in `sample_images/`. Upload an image instead.")
    else:
        selected_name = st.selectbox(
            "Choose a sample image",
            [p.name for p in samples],
        )
        sample_path = SAMPLE_DIR / selected_name
        bgr = cv2.imread(str(sample_path))
        if bgr is None:
            st.error(f"Could not read sample image: {sample_path.name}")
            st.stop()

        with st.spinner("Segmenting particles..."):
            df, overlay_bgr = analyze_frame(
                bgr,
                method=method,
                model=model,
                microns_per_px=microns_per_px,
                **method_kwargs,
            )

        col1, col2 = st.columns(2)
        col1.image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), caption="Original", use_container_width=True)
        col2.image(
            cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB),
            caption=f"Segmented Overlay ({len(df)} particles)",
            use_container_width=True,
        )
        render_results_section(df, bins=hist_bins, csv_prefix=sample_path.stem)

elif mode == "Upload Image":
    file = st.file_uploader(
        "Upload an optical/microscope image",
        type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
        key="image_uploader",
    )
    if file is not None:
        raw = np.frombuffer(file.getvalue(), dtype=np.uint8)
        bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if bgr is None:
            st.error("Could not decode the uploaded image.")
            st.stop()

        with st.spinner("Segmenting particles..."):
            df, overlay_bgr = analyze_frame(
                bgr,
                method=method,
                model=model,
                microns_per_px=microns_per_px,
                **method_kwargs,
            )

        col1, col2 = st.columns(2)
        col1.image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), caption="Original", use_container_width=True)
        col2.image(
            cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB),
            caption=f"Segmented Overlay ({len(df)} particles)",
            use_container_width=True,
        )
        render_results_section(df, bins=hist_bins, csv_prefix=Path(file.name).stem)

else:
    video_file = st.file_uploader(
        "Upload a video stream",
        type=["mp4", "avi", "mov", "mkv"],
        key="video_uploader",
    )
    c_stride, c_max = st.columns(2)
    frame_stride = int(
        c_stride.number_input("Process every Nth frame", min_value=1, max_value=60, value=5)
    )
    max_frames = int(
        c_max.number_input("Max frames to analyze", min_value=1, max_value=500, value=60)
    )

    if video_file is not None:
        st.info(
            "Video analysis aggregates detections across sampled frames without object tracking. "
            "Use this for flowing streams or preview counts."
        )
        suffix = Path(video_file.name).suffix or ".mp4"
        tmp_path: str | None = None
        cap = None
        all_frames: list[pd.DataFrame] = []
        per_frame_counts: list[dict] = []

        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(video_file.getvalue())
                tmp_path = tmp.name

            cap = cv2.VideoCapture(tmp_path)
            if not cap.isOpened():
                st.error("Could not open the uploaded video.")
                st.stop()

            progress = st.progress(0.0, text="Starting video analysis...")
            col_prev, col_chart = st.columns([3, 2])
            preview_slot = col_prev.empty()
            live_chart_slot = col_chart.empty()

            frame_idx = 0
            sampled_count = 0

            while sampled_count < max_frames:
                ok, bgr = cap.read()
                if not ok:
                    break
                if frame_idx % frame_stride != 0:
                    frame_idx += 1
                    continue

                frame_df, overlay_bgr = analyze_frame(
                    bgr,
                    method=method,
                    model=model,
                    microns_per_px=microns_per_px,
                    **method_kwargs,
                )
                if not frame_df.empty:
                    frame_df = frame_df.copy()
                    frame_df["frame"] = frame_idx
                    all_frames.append(frame_df)

                per_frame_counts.append({"frame": frame_idx, "count": len(frame_df)})
                sampled_count += 1

                progress.progress(
                    min(sampled_count / max_frames, 1.0),
                    text=f"Processed {sampled_count}/{max_frames} sampled frames (current: frame {frame_idx})",
                )
                preview_slot.image(
                    cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB),
                    caption=f"Frame {frame_idx} | Particles: {len(frame_df)}",
                    use_container_width=True,
                )

                # Refresh live PSD chart periodically for smoother playback
                if all_frames and (sampled_count == 1 or sampled_count % 3 == 0):
                    live_df = pd.concat(all_frames, ignore_index=True)
                    live_chart_slot.plotly_chart(
                        build_psd_figure(live_df, bins=hist_bins, title="Live Aggregated PSD"),
                        use_container_width=True,
                        key=f"live_psd_{sampled_count}",
                    )

                frame_idx += 1

            progress.progress(1.0, text=f"Finished processing {sampled_count} frames.")
        finally:
            if cap is not None:
                cap.release()
            if tmp_path is not None:
                Path(tmp_path).unlink(missing_ok=True)

        if per_frame_counts:
            trend_df = pd.DataFrame(per_frame_counts)
            st.line_chart(trend_df.set_index("frame")["count"], height=200)
            st.caption("Detected particle count per sampled frame")

        if not all_frames:
            st.warning("No particles detected across the sampled video frames.")
        else:
            combined_df = pd.concat(all_frames, ignore_index=True)
            combined_df["id"] = np.arange(1, len(combined_df) + 1)
            render_results_section(
                combined_df,
                bins=hist_bins,
                csv_prefix=f"{Path(video_file.name).stem}_video_particles",
                title="Aggregated Video Particle Size Distribution",
            )
