# Real-Time CV Object & Particle Size Analyzer

Manual particle sizing under a microscope is slow, repetitive, and prone to human bias—especially when dealing with hundreds of overlapping or irregularly shaped particles. This project automates that workflow into a real-time computer vision pipeline and interactive analytics dashboard.

Given an optical/microscopic image or video stream, the system segments individual particles, converts pixel geometry into physical units (microns), and computes live Particle Size Distribution (PSD) statistics.

---

## Core Design & Approach

Rather than relying on a single black-box model, I am building a modular, hybrid pipeline that lets users compare classical computer vision against deep learning depending on image quality and particle density:

1. **Classical Baseline (OpenCV):** Grayscale conversion, adaptive/Otsu thresholding, morphological filtering, and contour extraction for clean, high-contrast samples.
2. **Handling Overlaps (Watershed vs. YOLOv8-seg):** Clumped particles break naive contour detection. I will implement marker-controlled Watershed segmentation alongside pre-trained `YOLOv8-seg` instance segmentation so the pipeline can separate touching objects reliably.
3. **Geometric & Statistical Analysis:** For every segmented mask, the engine will compute:
   - Area, equivalent circular diameter ($D_{eq} = \sqrt{4A / \pi}$), and aspect ratio.
   - Calibrated physical measurements using a user-defined pixel-to-micron ($\mu\text{m/px}$) scale.
   - Distribution metrics ($D_{10}$, $D_{50}$, $D_{90}$ percentiles) alongside live histograms and cumulative PSD curves.
4. **Interactive Web Interface:** A Streamlit dashboard backed by Plotly for real-time parameter tuning, visual mask overlays, and one-click CSV report exports.

---

## Planned Pipeline Architecture

```text
[Image / Video Stream]
         │
         ▼
[Preprocessing] ──► Grayscale, Denoising, Thresholding / Morphology
         │
         ▼
[Segmentation]  ──► Contours (Clean) │ Watershed / YOLOv8-seg (Overlapping)
         │
         ▼
[Metric Engine] ──► Pixel-to-Micron Calibration, Equivalent Diameter, Aspect Ratio
         │
         ▼
[Streamlit UI]  ──► Annotated Overlay, Live PSD Curves (Plotly), CSV Export
