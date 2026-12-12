# Real-Time CV Object & Particle Size Analyzer

> **Status:** Planning stage. This README is the proposed approach and will evolve as the project progresses.

## Overview

Measuring particle sizes by hand in crystallization, pharmaceutical, and materials labs takes 15-30 minutes per sample. This project builds a **computer vision pipeline and interactive dashboard** that takes a microscope image, segments individual (including touching/overlapping) particles, measures them, and plots the particle size distribution (PSD) live.

Planned output of the app:

- Segmented overlay image
- Per-particle table: area, equivalent diameter, aspect ratio, circularity
- PSD histogram and cumulative curve, with D10 / D50 / D90
- Pixel-to-micron calibration set by the user
- Downloadable CSV report

## Approach

The segmentation method is **swappable**. A classical OpenCV pipeline and a YOLOv8-seg model both produce the same output (one mask per particle), so the measurement, statistics, and UI code does not care which one produced the masks. This keeps the CV logic testable without the dashboard, and lets us compare the two methods fairly.

```
image ──► preprocess ──► segmenter (classic | YOLOv8-seg) ──► masks
                                                               │
                  dashboard ◄── stats ◄── calibrate ◄── measure
```

### Planned repository structure

```
.
├── src/
│   ├── preprocess.py        # grayscale, denoise, thresholding, morphology
│   ├── segment_classic.py   # contours + distance-transform watershed
│   ├── segment_yolo.py      # YOLOv8-seg inference wrapper
│   ├── measure.py           # area, equivalent diameter, aspect ratio, circularity
│   ├── calibrate.py         # pixel -> micron conversion
│   ├── stats.py             # D10/D50/D90, span, cumulative distribution
│   └── viz.py               # overlays and Plotly charts
├── app.py                   # Streamlit dashboard
├── notebooks/               # Week 1-2 experiments, Colab/Kaggle training
├── samples/                 # 5-10 diverse test images
├── tests/                   # small synthetic-image tests
├── requirements.txt
└── README.md
```

## Dataset

Target material: **SEM (scanning electron microscope) images of metal powders**: grayscale, bright particles on a dark background, ranging from near-spherical to irregular, sparse to densely packed, at several magnifications.

Candidate open datasets from [Roboflow Universe](https://universe.roboflow.com/) (instance segmentation):

| Dataset | Images | Notes |
|---|---|---|
| [particleSegmentation](https://universe.roboflow.com/particleresearch/particlesegmentation-ifufn) | ~127 | Primary training set (SEM powders, mixed shapes and magnifications) |
| [Particle segmentation](https://universe.roboflow.com/particle-detection/particle-segmentation-nc4ao) | ~31 | SEM powders, mostly spherical; CC BY 4.0 |

Dataset plan:

- Combine both into one training pool, then export in YOLOv8 format.
- **Split by sample series, not randomly.** Many images are repeated shots of the same sample, so a random split would leak near-duplicates into validation and inflate scores. A whole series is held out as the test set, which also serves as an out-of-distribution check.
- Keep a few images from outside these datasets for a final qualitative test.
- Cite the datasets and respect their licenses.

**Known dataset limitations** (to be documented in the results): in dense images, dim background particles are often unlabelled, so models may undercount crowded scenes. Training and test images come from different magnifications, so pixel size is not comparable across images.

## 4-Week Roadmap

### Week 1: OpenCV contours and image processing (Learn)
- Grayscale, Otsu/adaptive thresholding, morphological operations, `findContours`.
- **Milestone:** script that counts objects in a clean image and draws bounding boxes with pixel areas.

### Week 2: Instance segmentation (Core MVP)
- Distance-transform **watershed** as the classical baseline for touching particles.
- Fine-tune **YOLOv8n-seg** (`ultralytics`) on the dataset above using Google Colab or Kaggle GPUs.
- Compute equivalent diameter (`sqrt(4A/π)`), area, aspect ratio, and circularity per mask.
- Compare classical vs. YOLO on the same held-out images.
- **Milestone:** accurate count and per-object size table from sample microscope images.

### Week 3: Interactive Streamlit dashboard
- Upload an image, set the pixel-to-micron calibration (e.g. "100 px = 50 µm").
- Show the segmented overlay, live PSD histogram and cumulative curve (Plotly), D10/D50/D90, and a CSV download.
- **Milestone:** full interactive CV analytics web app.

### Week 4: Polish, deploy, and demo
- Test on 5-10 diverse images, including noisy and overlapping cases, and document limitations honestly.
- Deploy to Streamlit Cloud, push to GitHub, record a 2-minute demo video.

## Evaluation

"Accurate" needs a number, so we will report:

- **Count error** vs. dataset labels (and manual counts on a few images).
- **Diameter error** vs. manual or label-derived measurements.
- **Mask quality** (mask mAP / IoU) for the YOLO model on the held-out split.
- A side-by-side comparison of watershed vs. YOLOv8-seg, including failure cases.

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| Small dataset (~150 images) | Fine-tune from a pretrained checkpoint, use augmentation, report results with this caveat |
| Incomplete labels in dense images | Document it; use the classical baseline as a cross-check |
| Heavy dependencies on Streamlit Cloud (no GPU, limited RAM) | Use `yolov8n-seg` on CPU and `opencv-python-headless`; keep requirements minimal |
| Different magnifications | Make calibration an explicit, required input in the app |
| Watershed over-segments textured SEM particles | Tune preprocessing; report the limitation |

## Tech stack

Python · OpenCV · NumPy · Ultralytics YOLOv8-seg · Plotly / Matplotlib · Streamlit · pandas

## Deliverables

- [ ] Modular Python CV pipeline (segmentation + geometric size calculation)
- [ ] Deployed Streamlit dashboard with live PSD curve and CSV export
- [ ] GitHub repo and 2-minute demo video
