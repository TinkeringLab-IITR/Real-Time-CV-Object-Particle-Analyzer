# Real-Time CV Object & Particle Size Analyzer

An automated tool that detects, segments and measures particles in microscope images and
reports their size distribution.

> **Status:** early development. This README is the initial plan and will be updated as modules
> are merged.

## 1. Problem

Particle sizes are often measured by hand from microscope images in crystallization,
pharmaceuticals and materials science. This is slow, subjective and hard to repeat.
**Goal:** given an image, detect and segment each particle, measure it, convert to physical units,
produce a particle size distribution (PSD) and show everything in a dashboard with CSV export.

## 2. Approach

Two segmentation methods are built and compared on the same images:

1. **Classical baseline (OpenCV):** blur, Otsu threshold, polarity correction, small-blob removal,
   distance transform and marker-based watershed.
2. **YOLOv8 instance segmentation**, fine-tuned on microscopy images (models pretrained on
   everyday objects are not expected to recognise microscopic particles).

Both output a label image (0 = background, 1..N = particles), so measurement, calibration, PSD and
the dashboard work with either.

## 3. Dataset

**EMPS** (Electron Microscopy Particle Segmentation): 465 electron microscopy images with
per-particle instance masks, taken from published papers. It is not stored in this repository
(download instructions will be added). We split **by source paper**, so images from one paper never
appear in two sets: train 317, validation 49, test 99 (test is used only once, for the final score).
EMPS is electron microscopy, so results may not carry over to optical microscopy.

## 4. Dashboard (Streamlit)

Upload an image, enter a known scale to calibrate, run segmentation, view the overlay, particle
table, summary statistics and PSD graphs, and download the CSV and processed image, with clear
errors for invalid images or failed segmentation.

## 5. Tech stack

Python, OpenCV, NumPy, scikit-image, SciPy, Pandas, Matplotlib, Plotly, PyTorch, Ultralytics
YOLOv8, Streamlit, Git/GitHub; training on Google Colab. This repository is GPL-3.0 and Ultralytics is AGPL-3.0, so licence
compatibility will be checked before any public deployment.

## 6. Planned structure

```
Real-Time-CV-Object-Particle-Analyzer/
├── app.py                          Streamlit dashboard
├── requirements.txt
├── README.md
├── src/
│   ├── preprocessing.py
│   ├── traditional_segmentation.py
│   ├── yolo_segmentation.py
│   ├── measurements.py
│   ├── calibration.py
│   ├── particle_distribution.py
│   └── visualization.py
├── notebooks/                      exploration and experiments
├── models/                         download instructions only
├── tests/
├── sample_images/
├── results/
└── docs/
```

Datasets and model weights are not committed.

## 7. Roadmap

1. Classical segmentation, split and evaluation code (in progress)
2. YOLOv8 training and comparison with the baseline
3. Measurement, calibration and PSD modules with tests
4. Streamlit dashboard
5. Testing, failure analysis, report, optional deployment and demo video

## 8. Known limitations

Overlapping particles hide part of their outline; physical sizes depend on correct calibration;
particles cut by the image border need a stated handling rule; results on electron microscopy
may not transfer to other imaging methods.

## 9. Contributor

GitHub: [@Ronak-F7](https://github.com/Ronak-F7)
