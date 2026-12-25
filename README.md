# Real-Time CV Object & Particle Size Analyzer

## Problem
Measuring particle sizes manually takes 15–30 minutes. This tool will detect,
outline and measure particles in microscope images and video.

## Approach
1. Fine-tune YOLOv8n-seg on an open-source particle dataset.
2. Build an OpenCV watershed baseline for comparison.
3. Measure area, equivalent diameter and aspect ratio from each mask.
4. Convert pixels to microns using a user-entered scale.
5. Show overlay, size histogram, cumulative curve and CSV export in Streamlit.

## Evaluation
Detection accuracy and size error, measured on images not used in training.


## Tools
Python, Ultralytics YOLOv8, OpenCV, NumPy, pandas, Plotly, Streamlit
