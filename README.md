# Real-Time CV Object & Particle Analyzer

## About the Project
The goal of this project is to build a Python program using OpenCV that can detect, count, and measure objects or particles in real time from a webcam or video feed.

## Basic Plan
Right now this is a rough plan and might change a bit as I start building:

- **Week 1:** Set up Python and OpenCV, get webcam/video input working, and try out basic image processing like grayscale, blur, thresholding, and finding contours.
- **Week 2:** Get a simple working version running that detects objects/particles in real time, draws boxes or outlines around them, and shows the count on screen.
- **Week 3:** Add actual analysis features like measuring area and size (using a reference object to convert pixels to real units), filtering out noise, and showing basic stats. Might also add a simple interface with Streamlit if time permits.
- **Week 4:** Fix bugs, test in different lighting conditions, clean up the code and README, and record the demo video.

## Tools I Plan to Use
- Python
- OpenCV
- NumPy
- Matplotlib / Streamlit (for graphs or a simple UI later)

---

## Week 1 Implementation

### Reference Results

**1. Standard Coin Reference (`data/sample_coins.jpg`)**
![Week 1 Pipeline on Sample Coins](outputs/coins/week1_pipeline.png)

**2. Synthetic Particle Benchmark (with noise-speck filtering)**
![Week 1 Pipeline on Synthetic Particles](outputs/synthetic/week1_pipeline.png)

### What Was Added
- `data/sample_coins.jpg`: standard top-down reference image (8 coins of varied sizes) for reproducible visual testing.
- `src/capture.py` (`FrameSource`): reads frames from a live webcam, a video file, or a static test image.
- `src/synthetic.py` (`generate_synthetic_scene`): generates a reproducible synthetic particle scene (with varied sizes, subtle shading, and noise specks) for instant camera-free testing.
- `src/preprocess.py` (`preprocess_frame`): converts BGR frames to grayscale, applies Gaussian blur, runs Otsu or Adaptive thresholding, and cleans up noise with morphological open/close.
- `src/contours.py` (`find_particle_contours`, `measure_contours`, `annotate_contours`, `format_metrics_table`): extracts outer contours, filters small specks, computes area, equivalent diameter, aspect ratio, and centroids, and renders clean overlays + a console summary table.
- `src/visualize.py` (`build_pipeline_grid`, `save_pipeline_outputs`): exports a 6-panel visual pipeline overview (`week1_pipeline.png`) and full-resolution annotated frame (`week1_annotated.png`).
- `src/week1_demo.py`: runnable demo with live OpenCV trackbars (`Blur`, `Adaptive`, `Invert`, `MinArea`), `--synthetic`, `--save-output`, and `--headless` modes.
- `tests/test_week1.py`: 5 unit tests verifying Otsu/Adaptive thresholding, synthetic metrics, image loading, headless CLI output, and saved pipeline visuals.

### Setup & How to Run (Week 1)
```bash
pip install -r requirements.txt

# Run on live webcam
python3 src/week1_demo.py

# Run on the standard coin reference photo and save visual outputs
python3 src/week1_demo.py --input data/sample_coins.jpg --headless --min-area 200 --save-output outputs/coins

# Run without a webcam on a synthetic scene and save visual outputs
python3 src/week1_demo.py --synthetic --headless --save-output outputs/synthetic

# Run unit tests
python3 -m unittest discover -s tests -v
```

---

## Week 2 Implementation

### Reference Results

**1. Touching-Particle Separation: Week 1 Contours vs. Week 2 Watershed (`6 merged` → `10 separated`)**
![Week 2 Touching Particle Separation](outputs/week2/touching/week2_comparison.png)

**2. Watershed Pipeline on Standard Coin Reference (`data/sample_coins.jpg` — 8/8 coins)**
![Week 2 Watershed Pipeline on Sample Coins](outputs/week2/coins/week2_watershed_pipeline.png)

**3. Real-Time Multi-Object Centroid Tracking & Live HUD (Persistent IDs, Trails, ~90 FPS)**
![Week 2 Real-Time Tracking Storyboard](outputs/week2/tracking/week2_realtime_tracking.png)

### What Was Added (Week 2)
- `src/watershed.py` (`fill_mask_holes`, `segment_watershed`, `WatershedConfig`): fills internal mask holes (such as reflections or coin engravings), computes the Euclidean Distance Transform, extracts per-blob relative foreground peaks (preserving small particles alongside large ones), and applies marker-controlled `cv2.watershed` to split touching or overlapping particles cleanly.
- `src/tracker.py` (`CentroidTracker`, `annotate_tracked_frame`): lightweight NumPy nearest-neighbor centroid tracker assigning persistent `ID #N` labels across video frames, drawing tapered motion trails, and rendering a live HUD (`Live Count`, `Unique Seen`, mode, and smoothed FPS).
- `src/synthetic.py` (`generate_touching_scene`, `SyntheticParticleStream`): adds reproducible touching-particle clusters and an animated moving-particle stream for camera-free Watershed and real-time tracking benchmarks.
- `src/visualize.py` (`build_watershed_grid`, `build_touching_comparison`, `build_tracking_storyboard`): generates 6-panel Watershed walkthroughs, Week 1 vs. Week 2 side-by-side comparisons, and multi-frame tracking storyboards.
- `src/week2_demo.py`: real-time runnable demo with live OpenCV trackbars (`DistPct`, `Blur`, `MinArea`, `Watershed`, `Trails`), webcam/video/image support, `--synthetic-touching`, `--synthetic-video`, `--save-output`, and `--headless` modes.
- `tests/test_week2.py`: 4 new unit tests (9 total across Week 1 & Week 2) verifying touching-particle separation, 8/8 coin segmentation, persistent ID tracking & deregistration, and CLI output export.

### How to Run (Week 2)
```bash
# Run real-time Watershed + centroid tracker on live webcam
python3 src/week2_demo.py

# Run Watershed pipeline on the standard coin reference photo
python3 src/week2_demo.py --input data/sample_coins.jpg --headless --min-area 200 --save-output outputs/week2/coins

# Compare Week 1 Contours vs. Week 2 Watershed on touching particles
python3 src/week2_demo.py --synthetic-touching --headless --min-area 80 --save-output outputs/week2/touching

# Run real-time tracking & FPS demo without a webcam
python3 src/week2_demo.py --synthetic-video --headless --min-area 60 --save-output outputs/week2/tracking

# Run all Week 1 + Week 2 unit tests
python3 -m unittest discover -s tests -v
```

---

## Week 3 Implementation

### Reference Results

**1. Calibrated Real-World Analysis on Sample Coins (`REF #1 = 28.0 mm`, `6.31 px/mm`, `D50 = 20.9 mm`)**
![Week 3 Analytics Dashboard on Sample Coins](outputs/week3/coins/week3_analytics_dashboard.png)

**2. Calibrated Analysis on Separated Touching Particles (`REF #1 = 12.0 mm`, `10/10` particles)**
![Week 3 Analytics Dashboard on Touching Particles](outputs/week3/touching/week3_analytics_dashboard.png)

### What Was Added (Week 3)
- `src/calibration.py` (`calibrate_from_reference_object`, `calibrate_from_scale`, `convert_to_physical_metrics`): converts pixel measurements into real-world millimeters (`mm`, `mm²`, perimeter `mm`) using a known reference object or manual `px/mm` scale, and computes circularity, solidity, and `Small / Medium / Large` size classes.
- `src/analytics.py` (`filter_contours_with_stats`, `compute_statistics`, `export_csv`, `export_json_summary`, `format_physical_table`): multi-stage artifact & noise rejection (area range, circularity, solidity, and optional border exclusion), industrial particle size percentiles (**D10 / D50 / D90**), and structured CSV + JSON report exports.
- `src/visualize.py` (`annotate_calibrated_frame`, `build_week3_analytics_dashboard`): renders gold reference highlights, size-class color coding, a physical millimeter scale bar, diameter distribution histogram with D10/D50/D90 markers, Area vs. Circularity scatter plot, and a calibration summary card.
- `src/week3_analyzer.py`: runnable CLI for calibrated analysis on webcam, images, `data/sample_coins.jpg`, or `--synthetic-touching`, exporting dashboard PNG, CSV, and JSON reports.
- `src/app_streamlit.py`: interactive Streamlit web UI with live sidebar calibration/filtering controls, KPI cards, dashboard preview, sortable data table, and 1-click CSV download.
- `tests/test_week3.py`: 4 new unit tests (**13 total** across Weeks 1–3) verifying reference calibration accuracy, shape/border noise rejection, D10/D50/D90 ordering, CSV/JSON CLI export, and Streamlit UI syntax.

### How to Run (Week 3)
```bash
# Run calibrated Week 3 analysis on the standard coin reference (REF #1 = 28.0 mm)
python3 src/week3_analyzer.py --input data/sample_coins.jpg --ref-mm 28.0 --min-area 200 --headless --save-output outputs/week3/coins

# Run calibrated analysis on touching particles (REF #1 = 12.0 mm)
python3 src/week3_analyzer.py --synthetic-touching --ref-mm 12.0 --min-area 80 --headless --save-output outputs/week3/touching

# Launch the optional interactive Streamlit web UI
pip install streamlit
streamlit run src/app_streamlit.py

# Run all Week 1 + Week 2 + Week 3 unit tests
python3 -m unittest discover -s tests -v
```

---

## Week 4 Implementation (Polish, Lighting Robustness, Packaging & Demo Video)

### 1. 6-Condition Lighting Stress Benchmark (`Standard Otsu: 4/6` → `Robust Pipeline: 6/6 PASS`)
![Week 4 Lighting Stress Test](outputs/week4/week4_lighting_stress_test.png)

| Lighting Condition | Standard Otsu | Robust Pipeline (2D Quad + CLAHE) | Mean Diameter (mm) | Drift vs. Baseline | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Normal Studio (Baseline)** | `8/8` | **`8/8`** | `21.00 mm` | `0.00 mm` | ✅ PASS |
| **2. Low Light (Dim -58%)** | `8/8` | **`8/8`** | `21.01 mm` | `0.01 mm` | ✅ PASS |
| **3. Overexposed / Glare** | `8/8` | **`8/8`** | `20.98 mm` | `0.01 mm` | ✅ PASS |
| **4. Heavy Directional Shadow** | `4/8` | **`8/8`** | `21.00 mm` | `0.00 mm` | ✅ PASS |
| **5. Spotlight Vignette** | `1/8` | **`8/8`** | `20.98 mm` | `0.02 mm` | ✅ PASS |
| **6. High-ISO Sensor Noise** | `8/8` | **`8/8`** | `21.04 mm` | `0.04 mm` | ✅ PASS |

### 2. Showcase Demo Video (`outputs/week4/demo_video.mp4` — 720p, 10.5s)
![Week 4 Demo Video Keyframe Preview](outputs/week4/week4_demo_preview.png)

👉 **[Download / Watch `outputs/week4/demo_video.mp4`](outputs/week4/demo_video.mp4)** *(4-scene 720p showcase: calibrated coin sizing, Watershed touching-particle wipe, live centroid tracking with trails, and heavy shadow robustness)*

### What Was Added (Week 4)
- **2D Quadratic Background Illumination Normalization & CLAHE (`src/preprocess.py`):** fits a smooth 2D quadratic illumination surface $B(x, y)$ via iteratively reweighted least squares (suppressing dark/bright foreground objects) and divides out heavy shadows & spotlight vignettes before CLAHE + Otsu thresholding (`--robust-lighting` flag in `src/week3_analyzer.py`).
- **6-Condition Lighting Stress Benchmark (`src/lighting_benchmark.py`):** quantitatively compares standard vs. robust segmentation across Normal, Low Light, Overexposed, Directional Shadow, Spotlight Vignette, and High-ISO Noise, exporting `outputs/week4/week4_lighting_stress_test.png` and `outputs/week4/week4_lighting_report.json`.
- **Automated 720p Demo Video Recorder (`src/record_demo.py`):** renders the 4-scene showcase `outputs/week4/demo_video.mp4` (252 frames @ 24 FPS) and `outputs/week4/week4_demo_preview.png`.
- **Installable Packaging & Unified CLI (`pyproject.toml`, `src/main.py`):** package installable via `pip install -e .` (or `pip install -e ".[ui]"` for Streamlit) with unified CLI `python3 src/main.py <week1|week2|week3|benchmark|record-demo|ui>`.
- **Full 4-Week Test Suite (`tests/test_week4.py`):** **16/16 passing unit tests** across Weeks 1–4.

### Unified Quick Start (All 4 Weeks)
```bash
# Install as an editable package (add .[ui] for Streamlit)
pip install -e .

# Unified CLI launcher
python3 src/main.py week1 --synthetic --headless --save-output outputs/synthetic
python3 src/main.py week2 --synthetic-touching --headless --save-output outputs/week2/touching
python3 src/main.py week3 --input data/sample_coins.jpg --ref-mm 28.0 --robust-lighting --headless --save-output outputs/week3/coins
python3 src/main.py benchmark --save-output outputs/week4
python3 src/main.py record-demo --save-output outputs/week4
python3 src/main.py ui

# Run all 16 unit tests (Weeks 1-4)
python3 -m unittest discover -s tests -v
```
