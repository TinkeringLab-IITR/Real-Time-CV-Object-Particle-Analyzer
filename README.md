# Particle Size Analyzer

## Project Proposal

### Objective

Develop an image-based particle size analysis application that automatically detects individual particles, measures their dimensions, and generates particle size distribution data from microscope images and videos.

### Proposed Approach

1. **Image Preprocessing**
   - Accept uploaded microscope images and videos.
   - Apply image enhancement, noise reduction, and preprocessing to improve particle detection.

2. **Particle Detection and Segmentation**
   - Use OpenCV-based thresholding and morphological operations for particle detection.
   - Apply distance-transform watershed segmentation to separate touching and overlapping particles.
   - Explore an optional YOLOv8-seg backend for more challenging images.

3. **Particle Measurement**
   - Extract particle contours and calculate area, equivalent diameter, major and minor axes, aspect ratio, circularity, and solidity.
   - Support pixel-to-micron calibration using a known reference scale.

4. **Particle Size Distribution**
   - Generate size distribution histograms and cumulative undersize curves.
   - Calculate statistical measures including mean, median, and D10, D50, and D90.
   - Export individual particle measurements as CSV data.

5. **Interactive Interface**
   - Build an interactive Streamlit dashboard for uploading images and videos, configuring analysis parameters, viewing measurements, and visualizing results.

### Technology Stack

- Python
- OpenCV
- NumPy
- SciPy
- scikit-image
- Pandas
- Streamlit
- Plotly
- pytest
- Ultralytics (optional, for YOLOv8-seg)

### Expected Outcome

An interactive tool for automated particle detection, measurement, and size distribution analysis, with support for image and video inputs, calibration, visualization, and structured data export.

The implementation will initially focus on classical image-processing techniques, with an optional deep-learning segmentation backend for more challenging particle images.