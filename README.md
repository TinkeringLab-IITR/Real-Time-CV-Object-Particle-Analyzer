# Real-Time CV Object & Particle Size Analyzer

## Problem & Goal
In labs and industrial processes (like crystallization, pharmaceuticals, and materials testing), measuring particle counts and sizes manually from microscope or camera images is slow and inconsistent. Simple thresholding alone also struggles when lighting is uneven or when particles touch and overlap.

The goal of this project is to build a modular Python computer vision pipeline and an interactive **Streamlit** dashboard that can take optical/microscope images or video streams, accurately segment individual and overlapping particles, convert pixel measurements into real-world units (microns), and plot live Particle Size Distribution (PSD) curves with CSV export.

---

## Proposed Technical Approach

### 1. Image Preprocessing & Classical Segmentation (OpenCV)
- **Illumination & Noise Cleanup:** Convert frames to grayscale, apply **CLAHE** (Contrast Limited Adaptive Histogram Equalization) to handle uneven microscope lighting, and denoise using Gaussian/median blur.
- **Mask Generation:** Use Otsu or adaptive thresholding followed by morphological opening/closing to remove dust speckles and fill small gaps inside particles.
- **Splitting Touching Particles (Watershed):** For clumped or touching particles, compute the Euclidean distance transform on the binary mask, extract sure-foreground peaks and sure-background regions, and apply `cv2.watershed` so adjacent particles are separated rather than counted as one large blob.
- **Noise & Edge Filtering:** Ignore tiny contours below a configurable minimum pixel area and optionally exclude particles clipped by the image border so size statistics stay accurate.

### 2. Instance Segmentation for Complex Scenes (YOLOv8-seg)
- Integrate a pre-trained **YOLOv8-seg** (`ultralytics`) segmentation model to handle overlapping objects or low-contrast optical/video scenes where classical thresholding breaks down.
- Support switching between **OpenCV (Contours / Watershed)** and **YOLOv8-seg** in the pipeline so users can compare speed vs. accuracy on different sample types.
- Explore testing/fine-tuning on open microscopy/particle datasets (e.g., from Roboflow Universe) if pre-trained weights need domain adaptation.

### 3. Geometric Measurements & Micron Calibration
For every detected mask or contour, compute:
- **Area:** Pixel count converted to `µm²` using the user-defined calibration scale (`pixels per micron`).
- **Equivalent Diameter (`d_eq`):** `sqrt(4 * Area / pi)`—standard diameter of a circle with the same area.
- **Aspect Ratio & Orientation:** Computed using the rotated minimum-area bounding box (`cv2.minAreaRect`) so measurements remain accurate regardless of particle rotation.
- **Circularity:** `4 * pi * Area / Perimeter^2` to help distinguish round particles from elongated crystals or remaining agglomerates.
- **Summary Statistics:** Live particle count, mean/median size, and standard **D10, D50, and D90** PSD percentiles.

### 4. Interactive Streamlit Dashboard & Real-Time Video Support
- **Inputs:** Support single image upload, multi-image testing, and video/webcam streams (with configurable frame-skipping or resizing to keep real-time processing smooth).
- **Controls:** Sidebar toggles for segmentation mode (`Contours`, `Watershed`, `YOLOv8-seg`), threshold/confidence sliders, minimum/maximum particle size filters, and pixel-to-micron calibration input.
- **Live Visuals & Export:**
  - Annotated overlay showing segmented masks/contours, particle IDs, and dimensions.
  - Interactive **Plotly** PSD histogram and cumulative size distribution curve.
  - Per-particle measurements table with one-click **CSV report download**.

---

## Planned Project Structure

```text
Real-Time-CV-Object-Particle-Analyzer/
├── app.py                  # Streamlit dashboard entry point
├── src/
│   ├── preprocess.py       # Grayscale, CLAHE, denoising, thresholding
│   ├── segment_cv.py       # OpenCV contours & Watershed segmentation
│   ├── segment_yolo.py     # YOLOv8-seg wrapper
│   ├── metrics.py          # Area, d_eq, aspect ratio, circularity, D10/D50/D90
│   └── calibration.py      # Pixel-to-micron conversion helpers
├── samples/                # Sample test images (clean, noisy, overlapping)
├── tests/                  # Unit tests using synthetic circles of known sizes
└── requirements.txt
```

---

## Milestones & Validation Plan
1. **Week 1 — OpenCV Contours Baseline:** Build preprocessing + `findContours` script for clean images, outputting count, bounding boxes, and pixel areas. Verify math using synthetic images with known circle radii.
2. **Week 2 — Overlapping Particle Segmentation:** Implement Watershed splitting and `YOLOv8-seg` inference; compute full per-particle geometric metrics (`Area`, `d_eq`, `Aspect Ratio`, `Circularity`).
3. **Week 3 — Streamlit Dashboard & PSD Analytics:** Connect the pipeline to Streamlit with live calibration, Plotly PSD histogram + cumulative curve, and CSV export.
4. **Week 4 — Testing, Deployment & Demo:** Benchmark and document failure cases across 5–10 diverse images (noisy, uneven lighting, dense overlap), deploy on **Streamlit Cloud**, and record a 2-minute walkthrough demo.

---

## Tech Stack
- **Language:** Python 3.10+
- **Computer Vision & DL:** OpenCV (`opencv-python`), Ultralytics (`YOLOv8-seg`), NumPy
- **Analytics & UI:** Streamlit, Plotly, Matplotlib, Pandas
- **Testing:** `pytest`
