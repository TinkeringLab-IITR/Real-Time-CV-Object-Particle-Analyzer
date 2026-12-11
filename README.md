# Real-Time CV Object & Particle Size Analyzer
 
**Status:** proposal (initial plan, will be refined as I build)
 
## Goal
Take a microscope or optical image of particles, separate each particle, measure its size in real units (micrometers), and show the size distribution on an interactive dashboard.
 
## Approach
1. **Classical OpenCV baseline.** Grayscale, thresholding, morphological clean-up, and `findContours` to count separated particles and measure their pixel areas.
2. **Touching particles.** Marker-based Watershed segmentation to split clumps. If time allows, compare against a pre-trained YOLOv8-seg model.
3. **Measurements.** For every particle: area, equivalent diameter, and aspect ratio. A set micrometer-per-pixel scale (from a scale bar or a reference object) converts these to real units.
4. **Statistics.** Count, mean and median size, D10 / D50 / D90, histogram and cumulative curve.
5. **Streamlit dashboard.** Upload an image, set the calibration, see the segmented overlay and live distribution charts, and download a CSV report.
6. **Validation.** Photograph objects of known size (such as coins) and report the measurement error.
7. 
## Tech stack
Python, OpenCV, NumPy, Pandas, Plotly, Streamlit (optional: Ultralytics YOLOv8)
## 4-week plan
| Week | Work |
|------|------|
| 1 | OpenCV basics: script that counts particles and draws boxes with pixel areas |
| 2 | Watershed for overlaps, size table (diameter, area, aspect ratio), optional YOLOv8-seg |
| 3 | Streamlit dashboard: calibration, overlay, PSD charts, CSV export |
| 4 | Test on 5-10 varied images, document limitations, deploy, record 2-minute demo |
 
## Known limitations (to be documented)
Heavily overlapping or out-of-focus particles, uneven lighting, and images without a reliable scale reference.
