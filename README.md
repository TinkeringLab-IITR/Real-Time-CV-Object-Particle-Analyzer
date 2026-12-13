# Real-Time CV Object & Particle Size Analyzer

A computer vision tool and web dashboard that detects objects or small particles (such as beads and pebbles) in an image, measures their sizes, plots a Particle Size Distribution (PSD), supports interactive single-particle and region-based inspection, and exports measurements to CSV[cite: 1].

## Proposed Approach

1. **Input & Quality Control**
   - Load sample images via file upload (`JPG`, `JPEG`, `PNG`) or live camera capture (`st.camera_input`), with a `Retake / Clear Image` reset action.
   - Check image sharpness automatically using Laplacian variance with an adjustable clarity threshold.

2. **Segmentation**
   - **OpenCV Watershed:** Flattens uneven background illumination, closes hollow bead rims and fills interior holes, and uses distance-transform markers to split touching particles with `#ID` overlays and centroid/bounding-box tracking.
   - **YOLOv8-seg:** Detects and segments everyday objects (`segment_with_yolo` in `week2.py`) with a configurable confidence threshold.

3. **Size Measurement & Calibration**
   - Measure object **Area**, **Equivalent Diameter**, and **Aspect Ratio** in pixels from contours/detections.
   - Convert pixel measurements to real-world units (`µm` and `µm²`) using either a **Direct (`µm/px`)** scale or **Scale Bar** calibration (`known_um / measured_px`).

4. **Streamlit Web Dashboard & Interactive Inspection**
   - Adjust input, clarity, segmentation, and calibration settings in the sidebar.
   - View side-by-side original and segmented images, summary count and `D10` / `D50` / `D90` metrics, a size frequency histogram, and a cumulative passing curve.
   - Inspect a single particle by ID (with highlighted bounding box and dimensions) or select a custom region using **Rectangle Box** or **Freehand Lasso** on the image to view region `D10` / `D50` / `D90` stats and download a **ROI CSV** alongside the full **Calibrated CSV** export.

## Tech Stack

- Python, OpenCV, Ultralytics (YOLOv8), NumPy[cite: 1]
- Streamlit, Pandas, Matplotlib, Plotly

## Roadmap

- [x] Image preprocessing & contour measurement[cite: 1]
- [x] Instance segmentation (YOLOv8-seg & Watershed with hollow-bead handling & `#ID` labels)[cite: 1]
- [x] Streamlit dashboard with live camera, clarity check, calibration, PSD charts, single-particle & manual ROI selection, and CSV exports[cite: 1]
- [ ] Final testing on varied samples, Streamlit Cloud deployment, and demo video[cite: 1]
