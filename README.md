# Real-Time CV Object & Particle Size Analyzer

A Python and Streamlit web app that detects overlapping particles and objects in images or short videos, measures their pixel and real-world micron dimensions, plots live Particle Size Distribution (PSD) curves, and exports results as a CSV report.

## Proposed Approach
1. **Image Preprocessing & Classical Segmentation (OpenCV Watershed):** Convert images to grayscale, apply thresholding and morphological cleanup to remove noise, and separate touching/overlapping particles using the Watershed algorithm (works out of the box with no model training).
2. **Instance Segmentation (Pre-trained YOLOv8-seg):** Add `ultralytics` (`yolov8n-seg`) as a second mode to segment everyday objects out of the box.
3. **Size Measurement & Calibration:** For each detected object mask/contour, calculate pixel area, equivalent diameter, and aspect ratio, then convert measurements to microns (µm) using a user-supplied pixel-to-micron scale.
4. **Interactive Analytics Dashboard (Streamlit + Plotly):** Build a web interface where users upload an image or video, set the calibration scale, switch segmentation modes, inspect the annotated overlay, view live PSD charts (histogram and cumulative curve), and download a CSV table.

## Roadmap
- **Phase 1 — Foundation & Image Preprocessing:** Set up the project structure, dependencies, and diverse sample images (clean, overlapping, and noisy). Implement grayscale conversion, thresholding, and noise removal with OpenCV.
- **Phase 2 — Segmentation & Size Calculation:** Build the OpenCV Watershed pipeline and the pre-trained YOLOv8-seg pipeline behind clean, modular Python functions. Compute count, area, equivalent diameter, aspect ratio, and micron-calibrated dimensions.
- **Phase 3 — Interactive Streamlit Dashboard:** Connect the CV pipeline to a Streamlit web app supporting image/video uploads, a pixel-to-micron scale input, segmented overlay display, live Plotly histogram and cumulative PSD curves, and downloadable CSV export.
- **Phase 4 — Testing, Deployment & Demo:** Test across 5–10 diverse images (including noisy and heavily overlapping cases), document observed limitations, deploy the app to Streamlit Community Cloud, finalize documentation, and record the 2-minute demo video.

## How Each Deliverable Will Be Completed
- **Modular Python CV Pipeline:** Split the core logic into two readable modules—`src/segmenter.py` (for OpenCV Watershed and YOLOv8-seg object segmentation) and `src/metrics.py` (for geometric calculations and pixel-to-micron conversion)—so the vision logic stays cleanly separated from the web UI.
- **Deployed Streamlit Dashboard with Live PSD Curve + CSV Export:** Build `app.py` using Streamlit and Plotly to display the annotated image/video frames, interactive size histogram, cumulative distribution curve, summary table, and one-click CSV download, then host it publicly on Streamlit Community Cloud using headless OpenCV dependencies.
- **GitHub Repository + 2-Minute Demo Video:** Maintain small, clear commits via Pull Requests to my personal branch, include 5–10 sample test images, document setup steps and limitations in this `README.md`, and record a concise 2-minute walkthrough covering image/video upload, calibration, live PSD plots, and CSV export.

## Planned Project Structure
- `app.py` — Streamlit dashboard (uploads, overlay, Plotly PSD charts, CSV export)
- `src/segmenter.py` — OpenCV Watershed & YOLOv8-seg segmentation pipelines
- `src/metrics.py` — Area, equivalent diameter, aspect ratio & micron calibration
- `sample_images/` — Diverse test images for validation and demo
- `requirements.txt` — Python dependencies