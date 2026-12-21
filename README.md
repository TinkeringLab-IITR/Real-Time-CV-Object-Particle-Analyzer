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
