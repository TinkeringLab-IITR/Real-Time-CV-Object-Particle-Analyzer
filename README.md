# ParticleLens

## Real-Time CV Object & Particle Size Analyzer

ParticleLens is a computer vision application for detecting, segmenting, and measuring particles in microscopy images and videos.

## Methodology

- Image preprocessing using OpenCV.
- Global and adaptive thresholding.
- Contour-based particle detection.
- Watershed segmentation for overlapping particles.
- Pixel-to-micron calibration.
- Equivalent diameter, area, and geometric measurements.
- Particle size distribution and cumulative distribution curves.
- Interactive Streamlit dashboard with CSV export.
- Quantitative benchmarking using synthetic and annotated microscopy datasets.
- Evaluation of segmentation limitations and measurement reliability.

## Development Status

Development began on 18 December 2026 in a separate personal repository. This submission describes the project's methodology for registration in the official repository.

Further work includes final video validation, documentation, deployment, and investigation of optional YOLOv8-seg integration.
