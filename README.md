# Real-Time CV Object & Particle Size Analyzer

## Project Overview

This project aims to automate particle detection, segmentation and size measurement from microscopic images and live microscope feeds using computer vision and deep learning.

The system will identify individual particles, including overlapping particles, calculate their dimensions and generate Particle Size Distribution (PSD) curves through an interactive dashboard.

## Proposed Technical Approach

The project will be developed using Python, OpenCV, YOLOv8-seg and Streamlit.

The implementation will consist of the following modules:

1. **Image Processing:** Preprocessing microscopic images using grayscale conversion, thresholding, noise removal and morphological operations.
2. **Particle Detection:** Detecting and counting individual particles using OpenCV contour detection.
3. **Instance Segmentation:** Integrating a pretrained YOLOv8 segmentation model to identify individual particles, including overlapping objects.
4. **Particle Measurement:** Calculating particle area, equivalent diameter and aspect ratio.
5. **Live Microscope Integration:** Capturing and processing frames from a connected digital microscope camera.
6. **Calibration:** Converting pixel measurements into actual physical dimensions using pixel-to-micron calibration.
7. **Statistical Analysis:** Generating particle size distribution histograms and cumulative distribution curves.
8. **Interactive Dashboard:** Developing a Streamlit application supporting image/video uploads, live camera processing, visualisation and CSV export.

## Technology Stack

- Python
- OpenCV
- NumPy
- Pandas
- YOLOv8-seg (Ultralytics)
- Streamlit
- Plotly / Matplotlib

## Expected Deliverables

- Modular computer vision and particle measurement pipeline.
- YOLOv8-based particle instance segmentation.
- Live microscope camera integration, subject to hardware compatibility.
- Interactive dashboard displaying particle measurements and size distributions.
- CSV export functionality.
- Documentation and demonstration video.

## Development Plan

Development will proceed incrementally, beginning with basic image processing and particle detection, followed by deep-learning-based segmentation, real-time camera integration, statistical analysis and dashboard development.

The implementation will be tested on different microscopic images to evaluate its performance and identify limitations.
