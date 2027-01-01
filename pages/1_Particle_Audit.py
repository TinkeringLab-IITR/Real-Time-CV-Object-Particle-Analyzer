import hashlib
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.audit_worker import PROJECTS
from src.measurements import measure_instances
from src.particle_audit import audit, overlay, run_model, validation_list
from src.real_benchmark import read_image, read_reference

st.set_page_config(page_title="Particle audit | ParticleLens", layout="wide")
st.caption("PARTICLELENS   /   YOLOv8s-seg   /   640 px")
st.title("Particle audit")
source = st.sidebar.radio("Image source", ["EMPS validation", "Upload image"])
labelled = source == "EMPS validation"
threshold = st.sidebar.slider("Minimum confidence", 0.05, 0.95, 0.35, 0.05)
st.sidebar.caption("0.35 is the selected setting. Moving the slider filters saved predictions.")
labels = None

try:
    if labelled:
        image_id = st.sidebar.selectbox("Validation image", validation_list())
        root = Path(os.getenv("PARTICLELENS_EMPS") or PROJECTS / "emps-source")
        image = read_image(root / "images" / f"{image_id}.png")
        labels = read_reference(root / "segmaps" / f"{image_id}.png")
        if labels.shape != image.shape[:2]:
            raise ValueError("Reference and image sizes differ")
        st.caption(f"EMPS   /   {image_id}   ·   One-to-one mask matching at IoU ≥ 0.50")
    else:
        file = st.file_uploader("Upload a microscopy image", type=["png", "jpg", "jpeg"])
        if file is None:
            st.info("Select an image to measure particles in pixels.")
            st.stop()
        image = cv2.imdecode(np.frombuffer(file.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Unable to read image")
        if max(image.shape[:2]) > 2048:
            raise ValueError("For this preview, use an image up to 2048 pixels per side.")
        image_id = "upload"
        st.caption("No reference masks available. Confidence is a model score. Accuracy is unknown.")
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    key = (image_id, image.shape, hashlib.sha256(image.tobytes()).hexdigest())
    if st.sidebar.button("Run YOLO", type="primary", width="stretch"):
        st.session_state.pop("audit_result", None)
        with st.spinner("Loading the local model and extracting particle masks…"):
            st.session_state.audit_result = (key, run_model(image))
    cached = st.session_state.get("audit_result")
    if cached is None or cached[0] != key:
        st.info("Choose Run YOLO in the sidebar. You can then adjust confidence without rerunning the model.")
        st.image(rgb, caption="Original image", width="stretch")
        st.stop()
    predictions = cached[1]
    rows = audit(predictions, threshold, labels)
except (OSError, KeyError, ValueError, RuntimeError, subprocess.TimeoutExpired, cv2.error) as exc:
    st.error(str(exc))
    st.stop()

discarded = sum(s >= threshold for s in predictions.empty_scores)
if discarded:
    st.warning(f"{discarded} empty masks were excluded.")
if len(predictions.scores) + len(predictions.empty_scores) >= 600:
    st.warning("The model reached its 600-detection limit. Counts may be incomplete.")

detected = [r[5] for r in rows if r[5] is not None]
measures = iter(measure_instances(detected, image.shape))
records = []
for status, pid, rid, score, iou, pred, ref in rows:
    values = next(measures) if pred is not None else {}
    record = dict(status=status, prediction_id=pid, reference_id=rid,
                  confidence=score, mask_iou=iou, diameter_px=values.get("diameter_px"),
                  reference_diameter_px=ref.diameter if ref is not None else None,
                  area_px2=values.get("area_px2"), circularity=values.get("circularity"),
                  aspect_ratio=values.get("aspect_ratio"), warning=values.get("quality_warning"))
    if not labelled:
        for col in ("reference_id", "reference_diameter_px", "mask_iou"):
            record.pop(col)
    records.append(record)

errors_only = False
if labelled:
    tp, fp, fn = [sum(r[0] == k for r in rows) for k in ("Matched", "Extra", "Missed")]
    st.subheader(f"Count difference {fp-fn:+d}  ·  {fp+fn} unmatched instances")
    for col, title, value in zip(st.columns(5), ["Reference", "Detected", "Matched", "Missed", "Extra"],
                                 [tp+fn, tp+fp, tp, fn, fp]):
        col.metric(title, value)
    st.markdown("🟢 Matched prediction　 🔴 Missed reference　 🟠 Extra prediction")
    errors_only = st.checkbox("Show only missed and extra particles")
else:
    st.subheader(f"{len(detected)} detected particles")
    st.caption("Blue masks show model predictions.")
left, right = st.columns(2)
left.image(rgb, caption="Original", width="stretch")
right.image(overlay(rgb, rows, errors_only), caption="Mask overlay", width="stretch")

if not rows:
    st.info("There are no particles to inspect at this threshold.")
    st.stop()
st.divider()
st.subheader("Particle inspector")
kinds = [k for k in ("Missed", "Extra", "Matched", "Prediction") if any(r[0] == k for r in rows)]
a, b = st.columns([1, 2])
kind = a.selectbox("Group", kinds)
indices = [i for i, r in enumerate(rows) if r[0] == kind]
def item_name(i):
    r = rows[i]
    return "   ·   ".join(t for t in (
        f"Prediction {r[1]}" if r[1] is not None else "",
        f"Reference {r[2]}" if r[2] is not None else "",
        f"Score {r[3]:.3f}" if r[3] is not None else "") if t)

index = b.selectbox("Particle", indices, format_func=item_name)
row = rows[index]
objects = [o for o in row[5:] if o is not None]
x0, y0 = [min(o.bounds[j] for o in objects) for j in (0, 1)]
x1, y1 = [max(o.bounds[j] + o.bounds[j+2] for o in objects) for j in (0, 1)]
pad = max(12, max(x1-x0, y1-y0)//3)
box = (max(0, x0-pad), max(0, y0-pad), min(rgb.shape[1], x1+pad), min(rgb.shape[0], y1+pad))
views = st.columns(3 if labelled else 2)
views[0].image(rgb[box[1]:box[3], box[0]:box[2]], caption="Original crop", width="stretch")
for col, obj, title, color in zip(views[1:], row[5:], ["Prediction", "Reference"],
                                   ["Prediction", "Matched"]):
    if obj is None:
        col.info(f"No matching {title.lower()}")
    else:
        zoom = overlay(rgb, [(color, None, None, None, None, obj, None)]).crop(box)
        col.image(zoom, caption=f"{title}  ·  Ø {obj.diameter:.2f} px", width="stretch")
st.dataframe(pd.DataFrame([records[index]]).round(4), hide_index=True, width="stretch")
with st.expander("All particle measurements"):
    table = pd.DataFrame(records)
    st.dataframe(table.round(4), hide_index=True, width="stretch")
    table.insert(0, "threshold", threshold)
    table.insert(0, "image_id", image_id)
    st.download_button("Download measurements CSV", table.to_csv(index=False).encode(),
                       file_name=f"audit_{image_id}_{threshold:.2f}.csv", mime="text/csv")
