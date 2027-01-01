# Real-Time CV Object & Particle Size Analyzer

An interactive computer vision web app that segments overlapping particles from images or video streams, converts pixel masks to physical micron measurements, plots live **Particle Size Distribution (PSD)** curves (`D10`, `D50`, `D90`, `Span`), and exports downloadable CSV reports.

Built with **OpenCV**, **YOLOv8-seg (`ultralytics`)**, **Plotly**, and **Streamlit**.

## Features

- **3 Interchangeable Segmentation Backends** (in `analysis.py`):
  - **YOLOv8-seg (Fine-tuned):** Deep-learning instance segmentation using `weights/best.pt` (`retina_masks=True`, configurable confidence, IoU, image size, and `max_det`).
  - **OpenCV Watershed:** Classical distance-transform + watershed segmentation for separating touching/overlapping objects on *any* lab image.
  - **OpenCV Contours:** Fast thresholding + morphology + `findContours` baseline for clean, high-contrast images.
- **Physical Calibration:** Enter `µm / pixel` directly or use the built-in known-length calculator (`known µm ÷ measured px`).
- **Rich Size & Shape Metrics:** Equivalent circular diameter, area (`px²` & `µm²`), perimeter (`µm`), rotation-invariant aspect ratio (`minAreaRect`), circularity, and `D10 / D50 / D90 / Span` summary KPIs.
- **Interactive Dashboard (`app.py`):**
  - Built-in sample images (`sample_images/`) for instant testing
  - Image & video upload with **live PSD chart updates** during video processing
  - Dual-axis histogram + cumulative passing `%` curve (Plotly)
  - Shape distribution scatter plot (Circularity vs. Aspect Ratio)
  - Exportable per-particle CSV and binned PSD summary CSV

## Project Structure

```text
Real-Time-CV-Object-Particle-Analyzer/
├── app.py                   # Interactive Streamlit dashboard
├── analysis.py              # Modular CV pipeline (YOLO + Contours + Watershed + PSD stats)
├── test_pipeline.py         # Quick smoke test for all backends
├── notebook.ipynb           # Kaggle GPU fine-tuning notebook (v2, excludes `mastic`)
├── weights/
│   └── best.pt              # Fine-tuned YOLOv8-seg weights (~7 MB)
├── sample_images/           # 6 unique test images for instant demoing
├── .streamlit/
│   └── config.toml          # Streamlit theme & upload settings
├── requirements.txt         # Python dependencies (uses opencv-python-headless for cloud deploy)
└── README.md
```

## Quick Start (Local)

> Requires Python 3.10–3.12 (Windows/macOS/Linux).

```bash
pip install -r requirements.txt
streamlit run app.py
```

Run the quick pipeline smoke test:

```bash
python test_pipeline.py
```

## Deploy to Streamlit Cloud

1. Push this repository (including `weights/best.pt` and `sample_images/`) to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Select this repository, your branch, and set **Main file path** to `app.py`.
4. Click **Deploy** — `requirements.txt` uses `opencv-python-headless` so no extra Linux system packages are required.

## Model Training Summary & Limitations

The included `weights/best.pt` was fine-tuned from `yolov8n-seg.pt` for 30 epochs at `imgsz=640` on the Roboflow `particle distribution.v1i.coco-segmentation` dataset (536 train / 40 val / 14 test images; 77 / 18 / 6 unique source images with zero cross-split leakage).

**Epoch 30 Validation Metrics (from Colab run):**

| Metric | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: |
| **Box** | 0.674 | 0.397 | 0.396 | 0.271 |
| **Mask** | 0.605 | 0.400 | 0.397 | 0.228 |

**Known Limitations (good things to improve next):**

1. **Dataset Domain:** The training images are **asphalt concrete cross-sections** (stone aggregates in dark bitumen binder), not general microscopy cells/crystals. For other sample types, use **OpenCV Watershed** or **Contours**, or fine-tune on a matching dataset.
2. **Merged `mastic` Class in v1 Weights:** The original v1 training run collapsed all COCO categories — including `mastic` (the binder matrix) — into class `0: particle`. The updated `notebook.ipynb` (v2) excludes `mastic` by default.
3. **Dense Tiny Particles & Mixed Resolutions:** Training images range from `151×189` to `4284×4032`, and **27.9%** of raw annotations are `< 50 px²` (`54.7%` are `< 200 px²`), causing ~55% of tiny particles to be missed at `imgsz=640`. The updated `notebook.ipynb` filters sub-pixel specks using a scale-invariant normalized area threshold (`MIN_NORM_AREA = 0.00005`) and trains `yolov8s-seg.pt` at `imgsz=1024`.
4. **No Video Tracking:** Video mode analyzes sampled frames independently without cross-frame object tracking, so slow or stationary particles can be counted across multiple frames.
5. **Default Calibration Scale:** The default `0.5 µm/px` is a placeholder — always calibrate against a known scale bar for real-world measurements.

## Re-training on Kaggle GPU

1. Upload the `particle distribution.v1i.coco-segmentation` folder (or `.zip`) as a Kaggle Dataset and click **Add Input**.
2. Import `notebook.ipynb` into Kaggle.
3. Under **Settings**, enable **Accelerator → GPU T4 x2** (or **P100**) and turn **Internet → On**.
4. Update `RAW_ROOT` in cell 3 to your dataset's exact `/kaggle/input/...` path, then click **Run All**. It excludes `mastic`, filters tiny specks, trains `yolov8s-seg.pt` at `imgsz=1024` for up to 80 epochs, evaluates on both `val` and `test`, and saves `/kaggle/working/best.pt`.
5. Download `best.pt` from the **Output** panel and replace `weights/best.pt`.

## Contributing Note

If submitting pull requests to the upstream repository (`TinkeringLab-IITR/Real-Time-CV-Object-Particle-Analyzer`), target your contributor branch (`harmaniitr`) as the base branch rather than `main`.
