# Particle Size Analyzer 🧪

Real-time computer-vision tool that turns microscope or optical images into a
**particle size distribution** in seconds, replacing 15–30 minutes of manual measurement
in labs working on crystallization, pharmaceuticals and materials science.

> Built for Tinkering Lab IITR Winter Projects 2026. 🚧 Work in progress, see [docs/ROADMAP.md](docs/ROADMAP.md).

## What it will do

1. Segment every particle, including touching and overlapping ones (OpenCV watershed or YOLOv8-seg)
2. Measure each one: area, equivalent circular diameter, aspect ratio, circularity
3. Convert pixels to microns using a calibration scale
4. Plot the size distribution live (histogram + cumulative curve, D10 / D50 / D90)
5. Export a CSV and a short report

## Tech stack

Python · OpenCV · Ultralytics YOLOv8 · NumPy / pandas · Plotly · Streamlit
