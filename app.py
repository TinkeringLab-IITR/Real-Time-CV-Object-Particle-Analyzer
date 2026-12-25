from pathlib import Path
import tempfile
import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from ultralytics import YOLO

st.set_page_config(page_title="Particle Size Analyzer", layout="wide")
st.title("Particle Size Analyzer")

DEFAULT_WEIGHTS = "content/runs/segment/train/weights/best.pt"


@st.cache_resource
def load_model(weights_path: str) -> YOLO:
    return YOLO(weights_path)


def resolve_weights_path(weights_input: str) -> Path | None:
    candidate = Path(weights_input)
    if candidate.exists():
        return candidate
    # Fallback in case the current working directory is already /content
    if weights_input.startswith("content/"):
        alt = Path(weights_input.removeprefix("content/"))
        if alt.exists():
            return alt
    return None


def analyze_frame(
    model: YOLO,
    rgb_frame: np.ndarray,
    scale: float,
    conf: float,
    min_area_px: float,
    max_det: int,
):
    preds = model.predict(rgb_frame, conf=conf, max_det=max_det, verbose=False)
    overlay = rgb_frame.copy()
    rows = []
    idx = 0

    for r in preds:
        if r.masks is None:
            continue
        for poly in r.masks.xy:
            if len(poly) < 3:
                continue
            cnt = poly.astype(np.int32).reshape((-1, 1, 2))
            area_px = cv2.contourArea(cnt)
            if area_px < min_area_px:
                continue
            idx += 1
            x, y, w, h = cv2.boundingRect(cnt)
            diam_um = 2.0 * np.sqrt(area_px / np.pi) * scale
            cv2.drawContours(overlay, [cnt], -1, (0, 255, 0), 2)
            rows.append(
                {
                    "area_um2": round(area_px * (scale**2), 2),
                    "diameter_um": round(diam_um, 2),
                    "aspect_ratio": round(w / h if h else 0.0, 2),
                }
            )

    return overlay, rows


def render_psd_chart(df: pd.DataFrame, title: str = "Particle Size Distribution"):
    vals = np.sort(df["diameter_um"].to_numpy())
    cdf = np.arange(1, len(vals) + 1) / len(vals) * 100.0
    fig = go.Figure(
        [
            go.Histogram(x=vals, nbinsx=20, name="Count"),
            go.Scatter(x=vals, y=cdf, name="Cumulative %", yaxis="y2"),
        ]
    )
    fig.update_layout(
        title=title,
        xaxis_title="Diameter (µm)",
        yaxis_title="Count",
        yaxis2=dict(
            title="Cumulative %",
            overlaying="y",
            side="right",
            range=[0, 100],
        ),
    )
    st.plotly_chart(fig, use_container_width=True)


weights_input = st.sidebar.text_input("Weights (.pt)", DEFAULT_WEIGHTS)
scale = st.sidebar.number_input("µm / pixel", 0.0001, 100.0, 0.5, format="%.4f")
conf = st.sidebar.slider("Confidence threshold", 0.05, 0.9, 0.25, 0.05)
min_area_px = st.sidebar.number_input("Min mask area (px²)", 0, 5000, 25)
max_det = st.sidebar.number_input("Max detections / frame", 100, 5000, 1000, step=100)

weights_path = resolve_weights_path(weights_input)
if weights_path is None:
    st.error(
        f"Weights not found at `{weights_input}` (also checked without leading `content/`)."
    )
    st.stop()

model = load_model(str(weights_path))
mode = st.radio("Input type", ["Image", "Video"], horizontal=True)

if mode == "Image":
    file = st.file_uploader(
        "Upload image",
        type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
        key="image_uploader",
    )
    if file is not None:
        raw = np.asarray(bytearray(file.getvalue()), dtype=np.uint8)
        bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if bgr is None:
            st.error("Could not decode the uploaded image.")
            st.stop()

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        overlay, rows = analyze_frame(model, rgb, scale, conf, min_area_px, int(max_det))
        df = pd.DataFrame(rows)
        if not df.empty:
            df.insert(0, "id", np.arange(1, len(df) + 1))

        st.image(overlay, caption=f"Particles: {len(df)}", use_container_width=True)
        if df.empty:
            st.warning("No particles passed the current filters.")
        else:
            render_psd_chart(df)
            st.dataframe(df, use_container_width=True)
            st.download_button(
                "Download CSV",
                df.to_csv(index=False),
                "particles.csv",
                "text/csv",
            )
else:
    video_file = st.file_uploader(
        "Upload video",
        type=["mp4", "avi", "mov", "mkv"],
        key="video_uploader",
    )
    frame_stride = st.number_input("Process every Nth frame", min_value=1, max_value=60, value=5)
    max_frames = st.number_input("Max frames to analyze", min_value=1, max_value=500, value=60)

    if video_file is not None:
        suffix = Path(video_file.name).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(video_file.getvalue())
            tmp_path = tmp.name

        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            Path(tmp_path).unlink(missing_ok=True)
            st.error("Could not open the uploaded video.")
            st.stop()

        progress = st.progress(0.0)
        preview_slot = st.empty()
        all_rows = []
        frame_idx = 0
        sampled_count = 0

        while sampled_count < int(max_frames):
            ok, bgr = cap.read()
            if not ok:
                break
            if frame_idx % int(frame_stride) != 0:
                frame_idx += 1
                continue

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            overlay, rows = analyze_frame(model, rgb, scale, conf, min_area_px, int(max_det))
            for r in rows:
                r["frame"] = frame_idx
                all_rows.append(r)

            sampled_count += 1
            progress.progress(min(sampled_count / int(max_frames), 1.0))
            preview_slot.image(
                overlay,
                caption=f"Frame {frame_idx} | Particles: {len(rows)}",
                use_container_width=True,
            )
            frame_idx += 1

        cap.release()
        Path(tmp_path).unlink(missing_ok=True)

        df = pd.DataFrame(all_rows)
        if df.empty:
            st.warning("No particles detected across the sampled video frames.")
        else:
            df.insert(0, "id", np.arange(1, len(df) + 1))
            c1, c2, c3 = st.columns(3)
            c1.metric("Total Detections", len(df))
            c2.metric("Mean Diameter (µm)", f"{df['diameter_um'].mean():.2f}")
            c3.metric("Median Diameter (µm)", f"{df['diameter_um'].median():.2f}")

            render_psd_chart(df, title="Aggregated Video Particle Size Distribution")
            st.dataframe(df, use_container_width=True)
            st.download_button(
                "Download CSV",
                df.to_csv(index=False),
                "video_particles.csv",
                "text/csv",
            )