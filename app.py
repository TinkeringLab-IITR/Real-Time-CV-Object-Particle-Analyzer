import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image
from streamlit_image_coordinates import streamlit_image_coordinates
from skimage.segmentation import find_boundaries

from src.traditional_segmentation import segment_classical
from src.yolo_segmentation import load_model, segment_yolo
from src.measurements import measure_particles
from src.calibration import scale_from_known_length, apply_calibration
from src.particle_distribution import psd_stats

# ---------- palette ----------
BURGUNDY, TAUPE, BROWN = "#7A2E3A", "#8A7B6C", "#3A322B"
INK, MUTED, CARD, LINE = "#2E2620", "#6B5E54", "#FBF8F3", "#E2D9CC"
METHODS = {"YOLOv8-seg": BURGUNDY, "Classical": TAUPE}

st.set_page_config(page_title="Particle Size Analyzer", layout="wide", initial_sidebar_state="expanded")

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');
html, body, .stApp, .stApp *:not([data-testid="stIconMaterial"]):not([class*="material"]) {{
  font-family: 'Manrope', sans-serif; }}
#MainMenu, footer {{ visibility: hidden; height: 0; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.6rem; max-width: 1400px; }}
.stApp {{ font-size: 16px; }}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] {{ background: {CARD}; border-right: 1px solid {LINE}; min-width: 290px; max-width: 320px; }}
[data-testid="stSidebarHeader"] {{ height: 2rem; min-height: 0; padding-top: .4rem; padding-bottom: 0; }}
[data-testid="stSidebarUserContent"] {{ padding-top: 0 !important; }}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{ gap: .7rem; }}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {{ font-size: 14px !important; }}
[data-testid="stSidebar"] input, [data-testid="stSidebar"] [data-baseweb="select"] {{ font-size: 14px !important; }}
[data-testid="stFileUploaderDropzone"] {{ padding: 12px 14px; }}
.side-brand {{ font-family: 'Manrope', sans-serif; font-size: 20px; font-weight: 700; color: {INK}; margin: 0 0 2px; }}
.step-lbl {{ font-size: 11px; letter-spacing: .14em; text-transform: uppercase; font-weight: 600;
             color: {MUTED}; margin: 20px 0 8px; }}
.hint {{ font-size: 13px; color: {MUTED}; line-height: 1.45; }}
/* method buttons: selected one filled burgundy */
[data-testid="stSidebar"] button[aria-checked] {{ min-height: 38px; padding: 0 16px; }}
[data-testid="stSidebar"] button[aria-checked] p {{ font-size: 14px !important; }}
[data-testid="stSidebar"] button[aria-checked="true"] {{ background: {BURGUNDY} !important;
  border-color: {BURGUNDY} !important; color: #fff !important; }}
[data-testid="stSidebar"] button[aria-checked="true"] p {{ color: #fff !important; }}

/* ---------- type ---------- */
[data-testid="stWidgetLabel"] p {{ font-size: 15px !important; font-weight: 500; color: {INK}; }}
.stMarkdown p, [data-testid="stCaptionContainer"] p {{ font-size: 15px; }}
div.title {{ font-family: 'Manrope', sans-serif !important; font-weight: 700; letter-spacing: -.01em; font-size: 40px !important;
             line-height: 1.05; color: {INK}; margin: 0; display: inline-block; vertical-align: middle; }}
.topbar {{ background: {BROWN}; border-radius: 12px; padding: 12px 24px; display: flex;
           justify-content: space-between; align-items: center; margin-bottom: 16px; }}
.brand {{ font-family: 'Manrope', sans-serif; font-size: 21px; font-weight: 800; color: #F3EEE6;
           text-transform: uppercase; letter-spacing: .12em; }}
.tag, .lbl {{ letter-spacing: .14em; text-transform: uppercase; font-weight: 600; }}
.tag {{ font-size: 11px; color: #CFC4B4; }}
.lbl {{ font-size: 12px; color: {MUTED}; margin-bottom: 6px; }}
.chip {{ display: inline-block; border-radius: 999px; padding: 2px 10px; color: #fff; font-weight: 600; font-size: 13px; }}
.cap {{ display: flex; justify-content: space-between; align-items: center; font-size: 14px; color: {MUTED}; padding: 6px 2px 0; }}
.status {{ display: inline-block; vertical-align: middle; margin-left: 16px; border-radius: 999px;
           padding: 5px 12px; font-size: 13px; font-weight: 500; }}
.status.ok {{ background: #EFE2E4; color: {BURGUNDY}; }}
.status.px {{ background: #ECE6DC; color: {MUTED}; }}
.count-line {{ font-size: 15px; color: {MUTED}; }}
.count-line b {{ color: {INK}; }}
/* tabs as pills: all dark brown, selected one burgundy */
[role="tablist"] {{ gap: 10px; border-bottom: none !important; box-shadow: none !important; flex-wrap: wrap; }}
[role="tab"] {{ display: inline-flex; align-items: center; cursor: pointer; margin: 0 !important; }}
[role="tab"]::after, [role="tab"]::before, [role="tablist"]::after {{ display: none !important; }}
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"], .react-aria-SelectionIndicator {{ display: none !important; }}
[role="tab"] {{ background: {BROWN} !important; border-radius: 999px !important; height: 42px;
  padding: 0 22px !important; border: none !important; transition: background .15s ease; }}
[role="tab"]:hover {{ background: #4A4037 !important; }}
[role="tab"][aria-selected="true"] {{ background: {BURGUNDY} !important; }}
[role="tab"] p {{ color: #EDE6DA !important; font-size: 13px !important; letter-spacing: .12em;
  text-transform: uppercase; font-weight: 600; }}
[role="tab"][aria-selected="true"] p {{ color: #fff !important; }}
[data-testid="stTabPanel"] {{ padding-top: 18px; }}
[data-testid="stMetricLabel"] p {{ font-size: 12px !important; letter-spacing: .12em; text-transform: uppercase; color: {MUTED}; }}
[data-testid="stMetricValue"] {{ font-size: 30px !important; font-weight: 600; }}

/* ---------- cards ---------- */
[data-testid="stMetric"] {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 12px; padding: 12px 16px; }}
[data-testid="stVerticalBlockBorderWrapper"] {{ background: {CARD}; border-radius: 14px; }}
.stDownloadButton button {{ border-radius: 10px; font-size: 15px; }}

/* ---------- start screen, footer ---------- */
.steps {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 16px; margin-top: 18px; }}
.step {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 14px; padding: 22px; animation: rise .55s ease both; }}
.step b {{ display: block; font-family: 'Manrope', sans-serif; font-size: 34px; color: {BURGUNDY}; line-height: 1; font-weight: 800; }}
.step span {{ display: block; margin-top: 10px; font-weight: 600; font-size: 17px; }}
.step p {{ margin: 6px 0 0; color: {MUTED}; font-size: 15px; }}
.foot {{ text-align: center; color: {MUTED}; font-size: 13px; margin: 36px 0 8px; letter-spacing: .04em; }}

/* ---------- motion ---------- */
@keyframes rise {{ from {{ opacity: 0; transform: translateY(14px); }} to {{ opacity: 1; transform: none; }} }}
@keyframes fade {{ from {{ opacity: 0; }} to {{ opacity: 1; }} }}
.topbar {{ animation: fade .6s ease-out; }}
[data-testid="stMetric"], [data-testid="stVerticalBlockBorderWrapper"] {{
  animation: rise .55s cubic-bezier(.2,.7,.2,1) both; transition: transform .2s ease, box-shadow .2s ease; }}
[data-testid="stMetric"]:hover {{ transform: translateY(-3px); box-shadow: 0 10px 24px rgba(58,50,43,.10); }}
[data-testid="stImage"] img {{ animation: fade .7s ease-out; border-radius: 8px; }}
.stButton button, .stDownloadButton button {{ transition: transform .15s ease, box-shadow .15s ease; }}
.stButton button:hover, .stDownloadButton button:hover {{ transform: translateY(-1px); box-shadow: 0 6px 16px rgba(122,46,58,.25); }}
@media (prefers-reduced-motion: reduce) {{
  *, *::before, *::after {{ animation: none !important; transition: none !important; }} }}
</style>
""", unsafe_allow_html=True)


# ---------- helpers ----------
@st.cache_resource
def get_model():
    return load_model("models/best.pt")


@st.cache_data(show_spinner=False)
def segment(img_bytes, method, conf):
    img = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
    if method == "YOLOv8-seg":
        return segment_yolo(img, get_model(), conf=conf)
    return segment_classical(img)


def overlay(img, labels, hex_color):
    """Translucent fill per particle plus a light outline. Returns RGB."""
    rgb = tuple(int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    mask = labels > 1
    tinted = img.copy()
    tinted[mask] = rgb[::-1]                                  # OpenCV uses BGR
    out = cv2.addWeighted(tinted, 0.45, img, 0.55, 0)
    out[find_boundaries(np.where(mask, labels, 0))] = (230, 238, 243)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def measure(labels, scale, unit):
    df = measure_particles(labels)
    if not df.empty:
        # number particles 1..N in reading order: rows of about one particle height, then left to right
        row_h = max(1.0, df["ecd_px"].median())
        df["_row"] = (df["centroid_y"] // row_h).astype(int)
        df = df.sort_values(["_row", "centroid_x"]).drop(columns="_row").reset_index(drop=True)
        df["particle_id"] = np.arange(1, len(df) + 1)
    if df.empty or scale is None:
        return df, "ecd_px", "px"
    return apply_calibration(df, scale, unit=unit), f"ecd_{unit}", unit


def add_ids(rgb, df):
    """Write each particle's ID at its centre (white text, dark outline)."""
    out = rgb.copy()
    fs = max(0.4, rgb.shape[1] / 1400)
    for pid, x, y in zip(df["particle_id"], df["centroid_x"], df["centroid_y"]):
        text = str(pid)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
        org = (int(x - tw / 2), int(y + th / 2))
        cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (40, 30, 25), 4, cv2.LINE_AA)
        cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 2, cv2.LINE_AA)
    return out


NICE = {"particle_id": "ID", "area_px": "Area (px²)", "ecd_px": "Diameter (px)",
        "major_axis_px": "Length (px)", "minor_axis_px": "Width (px)", "aspect_ratio": "Aspect ratio",
        "perimeter_px": "Perimeter (px)", "centroid_x": "x (px)", "centroid_y": "y (px)",
        "circularity": "Circularity"}


def nice_table(df, unit, show_all):
    """Readable column names; key columns only unless show_all."""
    u = "µm" if unit == "um" else unit
    names = dict(NICE)
    if unit != "px":
        names.update({f"ecd_{unit}": f"Diameter ({u})", f"major_axis_{unit}": f"Length ({u})",
                      f"minor_axis_{unit}": f"Width ({u})", f"perimeter_{unit}": f"Perimeter ({u})",
                      f"area_{unit}2": f"Area ({u}²)"})
        key = ["particle_id", f"ecd_{unit}", f"major_axis_{unit}", f"minor_axis_{unit}",
               "aspect_ratio", "circularity", f"area_{unit}2"]
    else:
        key = ["particle_id", "ecd_px", "major_axis_px", "minor_axis_px", "aspect_ratio", "circularity", "area_px"]
    cols = list(df.columns) if show_all else [c for c in key if c in df.columns]
    return df[cols].rename(columns=names).round(2)


def fmt(v):
    return "—" if v is None or pd.isna(v) else f"{v:,.1f}"


def style_fig(fig, height=340):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10),
                      paper_bgcolor=CARD, plot_bgcolor=CARD,
                      font=dict(family="Manrope, sans-serif", color=INK, size=13),
                      legend=dict(orientation="h", y=1.08, x=1, xanchor="right"), bargap=0.15)
    fig.update_xaxes(gridcolor=LINE, linecolor="#C8B9A6")
    fig.update_yaxes(gridcolor=LINE, zeroline=False)
    return fig


def image_card(col, image, caption, count=None, color=BURGUNDY):
    with col:
        with st.container(border=True):
            st.image(image, width="stretch")
            chip = f'<span class="chip" style="background:{color}">{count}</span>' if count is not None else ""
            st.markdown(f'<div class="cap"><span>{caption}</span>{chip}</div>', unsafe_allow_html=True)


# ---------- sidebar: three steps ----------
with st.sidebar:
    st.markdown('<div class="side-brand">Settings</div>', unsafe_allow_html=True)

    st.markdown('<div class="step-lbl">01 · Image</div>', unsafe_allow_html=True)
    file = st.file_uploader("Image", type=["png", "jpg", "jpeg", "tif", "tiff"], label_visibility="collapsed")

    st.markdown('<div class="step-lbl">02 · Method</div>', unsafe_allow_html=True)
    method = st.segmented_control("Method", list(METHODS), default="YOLOv8-seg",
                                  label_visibility="collapsed") or "YOLOv8-seg"
    conf = st.slider("Confidence", 0.05, 0.90, 0.25, 0.05, disabled=(method != "YOLOv8-seg"))

    st.markdown('<div class="step-lbl">03 · Calibration</div>', unsafe_allow_html=True)
    use_cal = st.toggle("Physical units", value=False)
    st.markdown('<div class="hint">Turn on to measure the scale bar on the image.</div>',
                unsafe_allow_html=True)
known, unit = 0.0, "nm"                                          # set in the calibration panel

st.markdown('<div class="topbar"><div class="brand">Particle Size Analyzer</div>'
            '<div class="tag">Microscopy · Segmentation · PSD</div></div>', unsafe_allow_html=True)

FOOTER = ('<div class="foot">YOLOv8n-seg trained on EMPS · Electron Microscopy Particle Segmentation '
          'dataset · test F1 0.90</div>')

# ---------- start screen ----------
if file is None:
    st.markdown(
        '<div class="title">Measure particles in seconds</div>'
        '<div class="steps">'
        '<div class="step"><b>01</b><span>Upload</span><p>A microscope image: PNG, JPG or TIF.</p></div>'
        '<div class="step" style="animation-delay:.08s"><b>02</b><span>Segment</span>'
        '<p>YOLOv8-seg or the classical OpenCV method.</p></div>'
        '<div class="step" style="animation-delay:.16s"><b>03</b><span>Calibrate</span>'
        '<p>Click the scale bar to get sizes in nm or µm.</p></div>'
        '</div>' + FOOTER, unsafe_allow_html=True)
    st.stop()

img_bytes = file.getvalue()
img = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
if img is None:
    st.error("This file could not be read as an image. Try PNG or JPG.")
    st.stop()
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
with st.sidebar:
    st.caption(f"{file.name} · {img.shape[1]} × {img.shape[0]} px")

# ---------- click-to-measure calibration ----------
if st.session_state.get("pts_file") != file.name:              # new image: forget old clicks
    st.session_state.pts, st.session_state.pts_file = [], file.name
    st.session_state.last_click = None

scale = None
if use_cal:
    with st.container(border=True):
        st.markdown('<div class="lbl">Measure the scale bar</div>', unsafe_allow_html=True)
        st.caption("Click both ends of the scale bar, then enter the value written on it.")
        pts = st.session_state.pts
        disp = img_rgb.copy()
        dot = max(3, img.shape[1] // 160)
        for p in pts:
            cv2.circle(disp, p, dot, (122, 46, 58), -1)
        if len(pts) == 2:
            cv2.line(disp, pts[0], pts[1], (122, 46, 58), max(1, dot // 2))

        left, right = st.columns([3, 2], gap="large")
        with left:
            disp_w = min(640, img.shape[1])
            click = streamlit_image_coordinates(Image.fromarray(disp), key="scale_click", width=disp_w)
        if click and click != st.session_state.last_click:
            st.session_state.last_click = click
            f = img.shape[1] / disp_w                             # display px -> image px
            st.session_state.pts = (pts + [(int(click["x"] * f), int(click["y"] * f))])[-2:]
            st.rerun()

        with right:
            vc = st.columns([1.4, 1])
            known = vc[0].number_input("Scale bar value", min_value=0.0, value=100.0, key="known")
            unit = vc[1].selectbox("Unit", ["nm", "um"], format_func=lambda u: "µm" if u == "um" else u,
                                   key="unit")
            measured = float(np.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])) if len(pts) == 2 else 0.0
            length_px = st.number_input("Bar length (px)", min_value=0.0, value=round(measured, 1),
                                        key=f"len_{measured}")
            u_ = "µm" if unit == "um" else unit
            if known > 0 and length_px > 0:
                scale = scale_from_known_length(known, length_px)
                st.markdown(f'<div class="lbl" style="margin-top:18px">Scale</div>'
                            f'<div style="font-size:22px;font-weight:600;color:{BURGUNDY}">1 px = {scale:.4g} {u_}</div>'
                            f'<div class="count-line">{known:g} {u_} = {length_px:.1f} px</div>',
                            unsafe_allow_html=True)
            else:
                st.markdown(f'<div style="background:#EFE7DC;border-radius:10px;padding:12px 14px;margin-top:12px;'
                            f'font-size:14px;color:{MUTED}">Click both ends of the scale bar. '
                            f'Results stay in pixels until then.</div>', unsafe_allow_html=True)
            st.write("")
            if st.button("Reset clicks"):
                st.session_state.pts, st.session_state.last_click = [], None
                st.rerun()

# ---------- segment ----------
with st.spinner("Segmenting…"):
    labels = segment(img_bytes, method, conf)
df, size_col, size_unit = measure(labels, scale, unit)
shown_unit = "µm" if size_unit == "um" else size_unit

# ---------- title row ----------
if scale is None:
    chip = '<span class="status px">Sizes in pixels</span>'
else:
    u_ = "µm" if unit == "um" else unit
    chip = f'<span class="status ok">1 px = {scale:.4g} {u_}</span>'
head = st.columns([4, 1])
head[0].markdown(f'<div class="title">Results</div>{chip}', unsafe_allow_html=True)
show_ids = head[1].toggle("Show IDs", value=True)

tab_over, tab_dist, tab_parts, tab_cmp = st.tabs(["Overview", "Distribution", "Particles", "Compare"])

if df.empty:
    for t in (tab_over, tab_dist, tab_parts):
        t.warning("No particles found. Try the other method or a lower confidence.")
else:
    stats = psd_stats(df[size_col])
    ov = overlay(img, labels, METHODS[method])
    if show_ids:
        ov = add_ids(ov, df)

    # ---------- Overview ----------
    with tab_over:
        m = st.columns(5)
        m[0].metric("Particles", stats["count"])
        for col, key in zip(m[1:], ["mean", "D10", "D50", "D90"]):
            col.metric(f"{key.capitalize() if key == 'mean' else key} ({shown_unit})", fmt(stats[key]))
        ic = st.columns(2)
        image_card(ic[0], img_rgb, "Original")
        image_card(ic[1], ov, f"Segmented · {method}", len(df), METHODS[method])

    # ---------- Distribution ----------
    with tab_dist:
        sm = st.columns(4)
        sm[0].metric(f"Std dev ({shown_unit})", fmt(stats["std"]))
        sm[1].metric(f"Min ({shown_unit})", fmt(stats["min"]))
        sm[2].metric(f"Max ({shown_unit})", fmt(stats["max"]))
        sm[3].metric("Mean circularity",
                     f"{df['circularity'].mean():.2f}" if "circularity" in df else "—")
        gc = st.columns(2)
        with gc[0], st.container(border=True):
            st.markdown('<div class="lbl">Size distribution</div>', unsafe_allow_html=True)
            fig = go.Figure(go.Histogram(x=df[size_col], nbinsx=25, marker_color=BURGUNDY))
            fig.update_xaxes(title=f"Equivalent diameter ({shown_unit})")
            fig.update_yaxes(title="Particles")
            st.plotly_chart(style_fig(fig), width="stretch")
        with gc[1], st.container(border=True):
            st.markdown('<div class="lbl">Cumulative</div>', unsafe_allow_html=True)
            s = np.sort(df[size_col].values)
            fig = go.Figure(go.Scatter(x=s, y=np.arange(1, len(s) + 1) / len(s) * 100,
                                       line=dict(color=BURGUNDY, width=2.5)))
            for key, y in [("D10", 0.95), ("D50", 0.80), ("D90", 0.65)]:
                fig.add_vline(x=stats[key], line_dash="dot", line_color=MUTED)
                fig.add_annotation(x=stats[key], y=y, yref="paper", text=key, showarrow=False,
                                   xanchor="left", xshift=4, font=dict(color=MUTED, size=12),
                                   bgcolor=CARD)
            fig.update_xaxes(title=f"Equivalent diameter ({shown_unit})")
            fig.update_yaxes(title="Cumulative %", range=[0, 102])
            st.plotly_chart(style_fig(fig), width="stretch")
        if len(df) < 20:
            st.caption("Fewer than 20 particles: D10 and D90 are not reliable.")

    # ---------- Particles ----------
    with tab_parts:
        with st.container(border=True):
            tc = st.columns([4, 1])
            tc[0].markdown(f'<div class="count-line"><b>{len(df)} particles</b> · '
                           f'IDs match the numbers on the segmented image</div>', unsafe_allow_html=True)
            show_all = tc[1].toggle("All columns", value=False)
            table = nice_table(df, size_unit, show_all)
            fmt_cols = {c: st.column_config.NumberColumn(format="%.0f" if c.startswith(("Area", "ID")) else "%.2f")
                        for c in table.columns}
            st.dataframe(table, width="stretch", hide_index=True, column_config=fmt_cols,
                         height=min(460, 35 * (len(table) + 1) + 3))
            d = st.columns([1, 1, 5], gap="small")
            d[0].download_button("Download CSV", df.to_csv(index=False), "particles.csv",
                                 "text/csv", type="primary")
            ok, png = cv2.imencode(".png", cv2.cvtColor(ov, cv2.COLOR_RGB2BGR))
            d[1].download_button("Download overlay", png.tobytes(), "overlay.png", "image/png")

# ---------- Compare ----------
with tab_cmp:
    results = {}
    with st.spinner("Running both methods…"):
        for name in ["Classical", "YOLOv8-seg"]:
            lab = segment(img_bytes, name, conf)
            results[name] = (lab, *measure(lab, scale, unit))

    ic = st.columns(3)
    image_card(ic[0], img_rgb, "Original")
    for col, name in zip(ic[1:], ["Classical", "YOLOv8-seg"]):
        lab, d_, _, _ = results[name]
        image_card(col, overlay(img, lab, METHODS[name]), name, len(d_), METHODS[name])

    rows, frames = [], []
    for name, (lab, d_, scol, _) in results.items():
        st_ = psd_stats(d_[scol]) if not d_.empty else {"count": 0}
        rows.append({"Method": name, "Particles": st_["count"],
                     f"Mean ({shown_unit})": fmt(st_.get("mean")),
                     f"D50 ({shown_unit})": fmt(st_.get("D50")),
                     f"D90 ({shown_unit})": fmt(st_.get("D90"))})
        if not d_.empty:
            frames.append(d_.assign(method=name))
    summary = pd.DataFrame(rows).set_index("Method").T.reset_index().rename(columns={"index": "Metric"})

    with st.container(border=True):
        st.markdown('<div class="lbl">Summary</div>', unsafe_allow_html=True)
        st.dataframe(summary.astype(str), width="stretch", hide_index=True)
        if frames:
            st.download_button("Download CSV", pd.concat(frames, ignore_index=True).to_csv(index=False),
                               "comparison.csv", "text/csv", type="primary")

st.markdown(FOOTER, unsafe_allow_html=True)