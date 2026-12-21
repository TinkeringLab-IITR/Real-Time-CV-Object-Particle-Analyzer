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

### What Was Added
- `src/capture.py` (`FrameSource`): reads frames from a live webcam, a video file, or a static test image.
- `src/preprocess.py` (`preprocess_frame`): converts BGR frames to grayscale, applies Gaussian blur, runs Otsu or Adaptive thresholding, and cleans up noise with morphological open/close.
- `src/contours.py` (`find_particle_contours`, `annotate_contours`): extracts outer contours, filters small specks, and draws bounding boxes, outlines, and object counts.
- `src/week1_demo.py`: runnable demo with live OpenCV trackbars (`Blur`, `Adaptive`, `Invert`, `MinArea`) and a `--headless` mode for quick CLI checks.
- `tests/test_week1.py`: unit tests verifying Otsu, Adaptive thresholding under uneven lighting, image loading, and headless CLI output.

### Setup & How to Run (Week 1)
```bash
pip install -r requirements.txt

# Run on live webcam
python3 src/week1_demo.py

# Run on a photo or video file
python3 src/week1_demo.py --input path/to/sample.jpg

# Run unit tests
python3 -m unittest discover -s tests -v
```
