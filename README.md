# Real-Time CV Object & Particle Size Analyzer — Proposed Approach

A tool that finds particles in microscope images or video, measures each one (area, equivalent diameter, aspect ratio) and shows a live particle size distribution (PSD) in a Streamlit dashboard with CSV export.

## Dataset

- **OpenCrystalData PolyS** (Kaggle, CC BY-SA 4.0): 2,300 grayscale microscope images (1360×1024) of polystyrene beads of known size (150, 300, 400, 500 µm) in 23 folders, with COCO polygon labels for 2,152 in-focus beads.
- Known bead sizes give a ground truth for checking size accuracy, not only detection.
- Split by folder, so no folder appears in two splits: 2.5 wt% folders = test, 3.3 wt% = validation, the rest = train.

## Pipeline

1. **Data exploration** — index images, convert labels, check bead counts and sizes per folder.
2. **Preprocessing** — background estimate (median of frames), deviation map, edge-sharpness filter to ignore out-of-focus beads.
3. **Classical detection (OpenCV)** — threshold → morphology → hole filling → watershed to split touching beads → circularity and edge-cut filters → measurements.
4. **Calibration** — convert pixels to µm using the known bead sizes on training folders only.
5. **Deep-learning segmentation** — fine-tune YOLOv8n-seg (Ultralytics, pretrained) on one class `particle` on a free cloud GPU, then tune hyperparameters with Optuna, choosing settings on validation only.
6. **Evaluation** — object-level precision/recall/F1 (IoU ≥ 0.5) and size error per bead size; the test split is used once, for the final model.
7. **Streamlit dashboard** — image, video or webcam input; YOLO with OpenCV fallback; overlay of detected particles; live PSD histogram and statistics; FPS display; CSV export.
8. **Testing and deployment** — deploy the app, write documentation, record a 2-minute demo.

## Tools

Python, OpenCV, NumPy, pandas, Ultralytics YOLOv8, Optuna, Streamlit, Jupyter notebooks (one per stage, shared code in a small Python module).

## Planned repository layout

```
notebooks/   one notebook per stage
src/         shared pipeline code
app.py       Streamlit dashboard
models/      trained weights (small)
docs/        notes and results
```

## Credits

Dataset: OpenCrystalData PolyS, CC BY-SA 4.0. Model: Ultralytics YOLOv8 (AGPL-3.0).
