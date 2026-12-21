# Real-Time CV Object & Particle Size Analyzer — Proposal

**Contributor:** Vaibhav Sharma (@vaibhavs2-cyber)

## Problem

Measuring particle sizes by hand under a microscope takes 15–30 minutes per sample in labs
working on crystallization, pharmaceuticals and materials science. The goal is to turn an
optical/microscope image (or a video stream) into a calibrated **particle size distribution
(PSD)** in seconds.

## Proposed approach

1. **Classical pipeline first (OpenCV):** grayscale → denoise → Otsu/adaptive threshold →
   morphology → contours. Touching particles are split with the **watershed** transform on the
   distance map.
2. **Deep-learning backend (YOLOv8-seg):** a pre-trained / fine-tuned instance-segmentation
   model behind the same interface, for crowded or low-contrast images. Both backends are
   compared on an open microscopy dataset (count error and size error).
3. **Measurements per particle:** area, equivalent circular diameter `d = 2·√(A/π)`,
   aspect ratio, circularity; particles cut by the image edge are excluded.
4. **Calibration:** pixel → micron scale from a scale bar, with the uncertainty it adds.
5. **Statistics:** D10 / D50 / D90, span, number- vs volume-weighted distributions.
6. **Validation:** synthetic images with known particle sizes as ground truth, plus a real
   SEM powder dataset (CC BY 4.0).
7. **Streamlit dashboard:** upload an image or video, set the calibration, see the segmented
   overlay, a live PSD histogram + cumulative curve, and download a CSV report.

## Tech stack

Python · OpenCV · Ultralytics YOLOv8-seg · NumPy / pandas / SciPy · Plotly · Streamlit · pytest + GitHub Actions

## Plan (4 weeks)

| Week | Work |
|---|---|
| 1 | Synthetic ground-truth generator, preprocessing, contour measurements, watershed |
| 2 | Calibration + PSD statistics, dataset loader, YOLOv8-seg backend, backend comparison |
| 3 | Streamlit dashboard (overlay, PSD, CSV/report), video mode, robustness tests |
| 4 | Deploy on Streamlit Community Cloud, README with validation and limitations, demo video |

## Deliverables

- Modular, tested Python CV pipeline (segmentation + geometric size calculation)
- Deployed Streamlit dashboard with live PSD curve and CSV export
- Documentation of method, validation results and limitations, plus a 2-minute demo video
