# ParticleVision — Real-Time CV Object & Particle Size Analyzer

## Project Overview

ParticleVision is a computer vision-based application designed to automate particle detection, size measurement and particle size distribution analysis from microscopic and optical images.

The project aims to reduce manual particle measurement efforts in materials science, pharmaceuticals and industrial applications.

## Proposed Approach

- Use OpenCV for image preprocessing, thresholding and morphological operations.
- Detect individual particles using contour detection.
- Implement watershed segmentation to separate touching particles.
- Calculate particle area, equivalent diameter and aspect ratio.
- Implement pixel-to-micron calibration.
- Generate particle size distribution histograms and cumulative distribution curves.
- Develop an interactive Streamlit dashboard with image upload, visualization and CSV export.
- Explore pretrained instance segmentation models if suitable for the selected datasets.

## Technology Stack

- Python
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Streamlit

## Development Roadmap

- Day 1: Image preprocessing and basic particle detection.
- Day 2: Advanced segmentation and particle measurements.
- Day 3: Calibration and statistical analysis.
- Day 4: Interactive Streamlit dashboard.
- Day 5: Testing, documentation, deployment and demonstration.

## Expected Deliverables

- Modular computer vision pipeline.
- Interactive particle analysis dashboard.
- Particle measurement reports and CSV export.
- GitHub documentation and a two-minute demonstration video.
