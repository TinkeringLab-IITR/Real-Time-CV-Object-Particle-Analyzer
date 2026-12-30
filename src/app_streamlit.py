"""Week 3 interactive Streamlit web interface for calibrated particle & object analysis.

Run with:
    streamlit run src/app_streamlit.py
"""

from pathlib import Path
import sys
import tempfile
import cv2
import numpy as np

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import streamlit as st  # noqa: E402

from analytics import FilterConfig, export_csv  # noqa: E402
from preprocess import PreprocessConfig  # noqa: E402
from synthetic import generate_touching_scene  # noqa: E402
from visualize import build_week3_analytics_dashboard  # noqa: E402
from watershed import WatershedConfig  # noqa: E402
from week3_analyzer import analyze_frame_physical  # noqa: E402


def main() -> None:
    st.set_page_config(page_title="Real-Time CV Particle Analyzer", layout="wide")
    st.title("Real-Time CV Object & Particle Analyzer (Week 3)")
    st.caption("Reference-object scale calibration (px -> mm), Watershed separation, shape filtering, and D10/D50/D90 statistics.")

    with st.sidebar:
        st.header("1. Input Source")
        source_mode = st.radio(
            "Choose image source",
            ["Standard Coin Reference", "Synthetic Touching Particles", "Upload Image"],
        )
        uploaded = st.file_uploader("Upload JPG/PNG", type=["jpg", "jpeg", "png", "bmp"]) if source_mode == "Upload Image" else None

        st.header("2. Calibration (Real Units)")
        cal_mode = st.radio("Calibration method", ["Reference Object (mm)", "Manual Scale (px/mm)"])
        ref_mm = st.number_input("Reference diameter (mm)", min_value=1.0, max_value=500.0, value=28.0, step=0.5)
        ref_id = st.number_input("Reference object ID (1 = largest)", min_value=1, max_value=50, value=1, step=1)
        manual_scale = (
            st.number_input("Pixels per mm", min_value=0.1, max_value=200.0, value=6.3, step=0.1)
            if cal_mode == "Manual Scale (px/mm)"
            else None
        )

        st.header("3. Segmentation & Filtering")
        use_watershed = st.checkbox("Enable Watershed separation", value=True)
        dist_ratio = st.slider("Watershed peak ratio", 0.30, 0.85, 0.65, 0.01)
        use_adaptive = st.checkbox("Adaptive thresholding (uneven lighting)", value=False)
        light_objects = st.checkbox("Light objects on dark background", value=False)
        min_area = st.slider("Min area (px^2)", 20, 1000, 150, 10)
        min_circ = st.slider("Min circularity", 0.0, 0.95, 0.45, 0.05)
        min_sol = st.slider("Min solidity", 0.0, 0.95, 0.70, 0.05)
        exclude_border = st.checkbox("Exclude border-touching particles", value=False)

    bgr_frame = None
    if source_mode == "Standard Coin Reference":
        sample_path = REPO_ROOT / "data" / "sample_coins.jpg"
        bgr_frame = cv2.imread(str(sample_path))
    elif source_mode == "Synthetic Touching Particles":
        bgr_frame, _ = generate_touching_scene()
    elif uploaded is not None:
        buf = np.frombuffer(uploaded.read(), dtype=np.uint8)
        bgr_frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)

    if bgr_frame is None:
        st.info("Upload an image in the sidebar or select one of the built-in references.")
        return

    overlay, physical_metrics, calibration, stats, filter_report = analyze_frame_physical(
        bgr_frame,
        prep_cfg=PreprocessConfig(use_adaptive=use_adaptive, invert_binary=not light_objects),
        ws_cfg=WatershedConfig(dist_thresh_ratio=dist_ratio, min_area_px=max(10.0, min_area * 0.5)),
        filter_cfg=FilterConfig(
            min_area_px=float(min_area),
            min_circularity=float(min_circ),
            min_solidity=float(min_sol),
            exclude_border_touching=exclude_border,
        ),
        use_watershed=use_watershed,
        ref_diameter_mm=float(ref_mm),
        ref_id=int(ref_id),
        manual_px_per_mm=float(manual_scale) if manual_scale else None,
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Detected", f"{stats.count}", f"-{filter_report.rejected_count} filtered")
    c2.metric("Scale", f"{calibration.pixels_per_mm:.2f} px/mm")
    c3.metric("Mean Diameter", f"{stats.mean_diam_mm:.2f} mm")
    c4.metric("Median (D50)", f"{stats.d50_mm:.2f} mm")
    c5.metric("D10 / D90", f"{stats.d10_mm:.1f} / {stats.d90_mm:.1f} mm")

    dashboard = build_week3_analytics_dashboard(
        overlay, physical_metrics, calibration, stats, filter_report
    )
    st.image(cv2.cvtColor(dashboard, cv2.COLOR_BGR2RGB), caption="Calibrated Detection & Distribution Dashboard", use_container_width=True)

    st.subheader("Per-Particle Calibrated Measurements")
    rows = [
        {
            "ID": f"#{m.particle_id}",
            "Role": "REF" if m.is_reference else "OBJ",
            "Size Class": m.size_class,
            "Diameter (mm)": round(m.equiv_diameter_mm, 2),
            "Area (mm^2)": round(m.area_mm2, 2),
            "Perimeter (mm)": round(m.perimeter_mm, 2),
            "Circularity": round(m.circularity, 3),
            "Solidity": round(m.solidity, 3),
            "Aspect Ratio": round(m.aspect_ratio, 3),
        }
        for m in physical_metrics
    ]
    st.dataframe(rows, use_container_width=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = export_csv(physical_metrics, str(Path(tmpdir) / "measurements.csv"))
        csv_bytes = csv_path.read_bytes()
    st.download_button(
        "Download Measurements CSV",
        data=csv_bytes,
        file_name="particle_measurements_week3.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
