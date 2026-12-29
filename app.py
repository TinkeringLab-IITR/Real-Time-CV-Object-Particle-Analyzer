"""
app.py
------
Streamlit web app for the particle size analyzer.

Run locally with:
    streamlit run app.py
"""

import os
import tempfile

import cv2
import imageio_ffmpeg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from measure import get_unit_labels, get_valid_particles, measure_masks, summarize_sizes
from segment import draw_overlay, load_model, segment_watershed, segment_yolo

IMAGE_TYPES = {"png", "jpg", "jpeg", "bmp", "tif", "tiff"}
VIDEO_TYPES = {"mp4", "avi", "mov", "mkv"}
MAX_OUTLINED_FRAMES = 300


@st.cache_resource
def get_yolo_model(model_path="best.pt"):
    """Load best.pt once and keep it in memory."""
    return load_model(model_path)


def plot_size_charts(valid_df, length_unit):
    """Draw a size histogram and a cumulative distribution curve."""
    diameters = valid_df["equivalent_diameter"].dropna().to_numpy(dtype=float)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    # 1. Size histogram
    ax1.hist(diameters, bins="auto", color="#2a9d8f", edgecolor="white")
    ax1.set_title("Particle Size Histogram")
    ax1.set_xlabel(f"Equivalent Diameter ({length_unit})")
    ax1.set_ylabel("Count")
    ax1.grid(axis="y", alpha=0.3)

    # 2. Cumulative curve (% of particles smaller than or equal to x)
    sorted_d = np.sort(diameters)
    cum_pct = np.arange(1, len(sorted_d) + 1) / len(sorted_d) * 100.0
    ax2.plot(sorted_d, cum_pct, color="#264653", linewidth=2)
    ax2.set_title("Cumulative Size Curve")
    ax2.set_xlabel(f"Equivalent Diameter ({length_unit})")
    ax2.set_ylabel("Cumulative % (by count)")
    ax2.set_ylim(0, 105)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    return fig


def show_results(image_rgb, df, masks, length_unit, area_unit, show_labels=True):
    """Display overlay, stats, charts, table, and CSV download for one analyzed image."""
    touches = df["touches_edge"].tolist() if not df.empty else []
    overlaps = df["overlapping"].tolist() if not df.empty and "overlapping" in df.columns else []
    classes = df["class"].tolist() if not df.empty and "class" in df.columns else []
    overlay = draw_overlay(
        image_rgb,
        masks,
        touches_edge=touches,
        overlapping=overlaps,
        classes=classes,
        show_labels=show_labels,
    )

    st.image(
        overlay,
        caption="Orange = edge | Magenta = overlapping (≤3 px) | Green = counted (sharp)",
        use_container_width=True,
    )

    stats = summarize_sizes(df)
    c1, c2, c3 = st.columns(3)
    c1.metric("Counted (sharp)", stats["valid"])
    c2.metric("Edge excluded", stats["excluded_edge"])
    c3.metric("Overlapping excluded", stats["excluded_overlapping"])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"Mean ({length_unit})", f"{stats['mean']:.2f}" if stats["mean"] is not None else "-")
    m2.metric(f"D10 ({length_unit})", f"{stats['d10']:.2f}" if stats["d10"] is not None else "-")
    m3.metric(f"D50 / Median ({length_unit})", f"{stats['d50']:.2f}" if stats["d50"] is not None else "-")
    m4.metric(f"D90 ({length_unit})", f"{stats['d90']:.2f}" if stats["d90"] is not None else "-")

    valid_df = get_valid_particles(df)
    if not valid_df.empty:
        fig = plot_size_charts(valid_df, length_unit)
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("No valid sharp, non-edge, non-overlapping particles left to plot.")

    # Rename columns in the displayed/exported table so units are always explicit.
    display_df = df.rename(
        columns={
            "area": f"area ({area_unit})",
            "equivalent_diameter": f"equivalent_diameter ({length_unit})",
        }
    )

    st.subheader("Measurements Table")
    st.dataframe(display_df, use_container_width=True)

    csv_bytes = display_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download CSV",
        data=csv_bytes,
        file_name="particle_measurements.csv",
        mime="text/csv",
    )


def run_on_image(image_rgb, method, model, conf, scale):
    """Segment and measure a single RGB image."""
    if method == "YOLOv8-seg (best.pt)":
        masks, confs, classes = segment_yolo(image_rgb, model, conf=conf)
    else:
        masks, confs, classes = segment_watershed(image_rgb)
    df = measure_masks(masks, microns_per_pixel=scale, confidences=confs, classes=classes)
    return masks, df


def process_outlined_video(cap, method, model, conf, scale, show_labels=True, max_frames=MAX_OUTLINED_FRAMES, progress_cb=None):
    """
    Segment up to `max_frames` frames, draw outlines with existing helpers,
    and write a browser-playable H.264 (yuv420p) MP4 using imageio-ffmpeg.
    Returns (mp4_bytes, per_frame_counts_df).
    """
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    limit = min(total_frames, max_frames)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_out:
        out_path = tmp_out.name

    rows = []
    writer = None
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        writer = imageio_ffmpeg.write_frames(
            out_path,
            (width, height),
            fps=fps,
            codec="libx264",
            pix_fmt_out="yuv420p",
            macro_block_size=1,
            output_params=["-movflags", "+faststart"],
        )
        writer.send(None)  # Start generator

        for f_idx in range(limit):
            ok, frame_bgr = cap.read()
            if not ok:
                break
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            masks, df = run_on_image(frame_rgb, method, model, conf, scale)

            touches = df["touches_edge"].tolist() if not df.empty else []
            overlaps = df["overlapping"].tolist() if not df.empty and "overlapping" in df.columns else []
            classes = df["class"].tolist() if not df.empty and "class" in df.columns else []
            overlay = draw_overlay(
                frame_rgb,
                masks,
                touches_edge=touches,
                overlapping=overlaps,
                classes=classes,
                show_labels=show_labels,
            )

            stats = summarize_sizes(df)
            label = (
                f"Frame {f_idx} | Counted: {stats['valid']} | "
                f"Edge: {stats['excluded_edge']} | Overlap: {stats['excluded_overlapping']}"
            )
            cv2.putText(
                overlay,
                label,
                (16, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 255, 255),
                4,
                cv2.LINE_AA,
            )
            cv2.putText(
                overlay,
                label,
                (16, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (20, 20, 20),
                2,
                cv2.LINE_AA,
            )

            writer.send(np.ascontiguousarray(overlay))
            rows.append(
                {
                    "frame": f_idx,
                    "counted": stats["valid"],
                    "edge_excluded": stats["excluded_edge"],
                    "overlapping_excluded": stats["excluded_overlapping"],
                }
            )

            if progress_cb is not None:
                progress_cb(f_idx + 1, limit)

        writer.close()
        writer = None

        with open(out_path, "rb") as f:
            video_bytes = f.read()
    finally:
        if writer is not None:
            writer.close()
        if os.path.exists(out_path):
            os.remove(out_path)

    counts_df = pd.DataFrame(
        rows,
        columns=["frame", "counted", "edge_excluded", "overlapping_excluded"],
    )
    return video_bytes, counts_df


def main():
    st.set_page_config(page_title="Particle Size Analyzer", layout="wide")
    st.title("Particle Size Analyzer")
    st.caption("Uses your YOLOv8n-seg model (best.pt) with an OpenCV watershed baseline for comparison.")

    # Sidebar settings
    st.sidebar.header("Settings")
    uploaded = st.sidebar.file_uploader(
        "Upload an image or video",
        type=sorted(IMAGE_TYPES | VIDEO_TYPES),
    )

    method = st.sidebar.radio(
        "Segmentation method",
        ["YOLOv8-seg (best.pt)", "OpenCV Watershed (baseline)"],
    )

    conf = st.sidebar.slider(
        "Confidence threshold (YOLO)",
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05,
    )

    scale_input = st.sidebar.number_input(
        "Scale (µm per pixel) — leave 0 for pixels",
        min_value=0.0,
        value=0.0,
        step=0.01,
        format="%.4f",
        help="Enter your microscope calibration in microns per pixel. Leave at 0 to report pixel units.",
    )
    scale = scale_input if scale_input > 0 else None
    length_unit, area_unit = get_unit_labels(scale)

    show_labels = st.sidebar.checkbox("Show particle ID numbers", value=True)
    compare_baseline = st.sidebar.checkbox("Also compare with Watershed baseline", value=False)

    if scale is None:
        st.info("No calibration scale entered. All sizes are currently shown in **pixels (px)**.")

    if uploaded is None:
        st.write("Upload a microscopy image or video in the sidebar to begin.")
        return

    ext = uploaded.name.rsplit(".", 1)[-1].lower()

    # Load YOLO model only if needed.
    model = None
    if method == "YOLOv8-seg (best.pt)" or compare_baseline:
        if not os.path.exists("best.pt"):
            st.error("Could not find best.pt in this folder.")
            return
        model = get_yolo_model("best.pt")

    # --- IMAGE MODE ---
    if ext in IMAGE_TYPES:
        image_rgb = np.array(Image.open(uploaded).convert("RGB"))
        masks, df = run_on_image(image_rgb, method, model, conf, scale)

        st.subheader(f"Results — {method}")
        show_results(image_rgb, df, masks, length_unit, area_unit, show_labels=show_labels)

        if compare_baseline and method == "YOLOv8-seg (best.pt)":
            st.divider()
            st.subheader("Comparison — OpenCV Watershed (baseline)")
            w_masks, w_df = run_on_image(
                image_rgb, "OpenCV Watershed (baseline)", model, conf, scale
            )
            show_results(image_rgb, w_df, w_masks, length_unit, area_unit, show_labels=show_labels)

    # --- VIDEO MODE ---
    elif ext in VIDEO_TYPES:
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}") as tmp:
            tmp.write(uploaded.read())
            video_path = tmp.name

        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                st.error("Could not open the uploaded video.")
                return

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
            video_mode = st.sidebar.radio(
                "Video mode",
                [
                    "Single frame (no repeat counting)",
                    "Multiple sampled frames (counts per frame)",
                    "Outlined video",
                ],
            )

            if video_mode == "Single frame (no repeat counting)":
                frame_idx = st.sidebar.slider("Frame number", 0, max(total_frames - 1, 0), 0)
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ok, frame_bgr = cap.read()
                if not ok:
                    st.error("Could not read that frame.")
                    return
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                masks, df = run_on_image(frame_rgb, method, model, conf, scale)
                st.subheader(f"Frame {frame_idx} — {method}")
                show_results(frame_rgb, df, masks, length_unit, area_unit, show_labels=show_labels)
            elif video_mode == "Outlined video":
                frames_to_run = min(total_frames, MAX_OUTLINED_FRAMES)
                st.info(
                    f"Processing is limited to the first **{MAX_OUTLINED_FRAMES} frames** "
                    f"(this video has {total_frames} frames, so {frames_to_run} will be processed). "
                    "Counts are shown **per frame only** — no total across frames, since tracking is not enabled."
                )

                if st.button("Process"):
                    bar = st.progress(0, text="Processing frames...")
                    video_bytes, counts_df = process_outlined_video(
                        cap,
                        method,
                        model,
                        conf,
                        scale,
                        show_labels=show_labels,
                        max_frames=MAX_OUTLINED_FRAMES,
                        progress_cb=lambda done, total: bar.progress(
                            done / total, text=f"Processed frame {done}/{total}"
                        ),
                    )
                    bar.empty()

                    if counts_df.empty:
                        st.error("Could not read any frames from the video.")
                        return

                    st.subheader(f"Outlined Video ({len(counts_df)} frames) — {method}")
                    st.video(video_bytes)
                    st.download_button(
                        label="Download Outlined Video (MP4)",
                        data=video_bytes,
                        file_name="outlined_particles.mp4",
                        mime="video/mp4",
                    )

                    st.subheader("Bead Count per Frame (no total — tracking not enabled)")
                    st.dataframe(counts_df, use_container_width=True)
            else:
                st.warning(
                    "Tracking is not enabled in this simple video mode. "
                    "The same particle appearing in multiple sampled frames "
                    "will be counted more than once in the combined table and charts."
                )
                step = st.sidebar.slider("Analyze every N frames", 1, max(min(total_frames, 120), 1), 15)
                max_frames = st.sidebar.slider("Max frames to analyze", 1, 30, 5)

                all_dfs = []
                preview_rgb = None
                preview_masks = []
                preview_df = pd.DataFrame()
                analyzed = 0

                for f_idx in range(0, total_frames, step):
                    if analyzed >= max_frames:
                        break
                    cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                    ok, frame_bgr = cap.read()
                    if not ok:
                        break
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    masks, df = run_on_image(frame_rgb, method, model, conf, scale)
                    if not df.empty:
                        df.insert(0, "frame", f_idx)
                        all_dfs.append(df)
                    if preview_rgb is None:
                        preview_rgb = frame_rgb
                        preview_masks = masks
                        preview_df = df
                    analyzed += 1

                if preview_rgb is None:
                    st.error("Could not read any frames from the video.")
                    return

                combined_df = pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame(
                    columns=[
                        "frame", "particle_id", "class", "area",
                        "equivalent_diameter", "aspect_ratio",
                        "touches_edge", "overlapping", "confidence",
                    ]
                )

                st.subheader(f"Preview of first analyzed frame ({analyzed} frames processed)")
                p_touches = preview_df["touches_edge"].tolist() if not preview_df.empty else []
                p_overlaps = preview_df["overlapping"].tolist() if not preview_df.empty and "overlapping" in preview_df.columns else []
                p_classes = preview_df["class"].tolist() if not preview_df.empty and "class" in preview_df.columns else []
                st.image(
                    draw_overlay(
                        preview_rgb,
                        preview_masks,
                        touches_edge=p_touches,
                        overlapping=p_overlaps,
                        classes=p_classes,
                        show_labels=show_labels,
                    ),
                    caption=(
                        "Preview overlay (first analyzed frame only): "
                        "Orange = edge | Magenta = overlapping (≤3 px) | Green = sharp. "
                        "Stats below combine all sampled frames."
                    ),
                    use_container_width=True,
                )

                stats = summarize_sizes(combined_df)
                c1, c2, c3 = st.columns(3)
                c1.metric("Counted sharp (may repeat)", stats["valid"])
                c2.metric("Edge excluded", stats["excluded_edge"])
                c3.metric("Overlapping excluded", stats["excluded_overlapping"])

                m1, m2 = st.columns(2)
                m1.metric(f"Mean ({length_unit})", f"{stats['mean']:.2f}" if stats["mean"] is not None else "-")
                m2.metric(f"D50 / Median ({length_unit})", f"{stats['d50']:.2f}" if stats["d50"] is not None else "-")

                valid_df = get_valid_particles(combined_df)
                if not valid_df.empty:
                    fig = plot_size_charts(valid_df, length_unit)
                    st.pyplot(fig)
                    plt.close(fig)

                display_df = combined_df.rename(
                    columns={
                        "area": f"area ({area_unit})",
                        "equivalent_diameter": f"equivalent_diameter ({length_unit})",
                    }
                )
                st.subheader("Combined Frame Detections (not deduplicated)")
                st.dataframe(display_df, use_container_width=True)
                st.download_button(
                    label="Download CSV",
                    data=display_df.to_csv(index=False).encode("utf-8"),
                    file_name="video_particle_detections.csv",
                    mime="text/csv",
                )
        finally:
            if "cap" in locals():
                cap.release()
            if os.path.exists(video_path):
                os.remove(video_path)


if __name__ == "__main__":
    main()
