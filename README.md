# Particle Size Analyzer

A simple Streamlit app for detecting and measuring particles in microscopy images and videos using a trained YOLOv8n-seg model (`best.pt`), with a classic OpenCV watershed method included as a baseline for comparison.
**Live app:** <https://real-time-cv-object-particle-analyzer-boceppmixjffjzbbbu7xtm.streamlit.app/>

## Files

- `best.pt` —YOLOv8n-seg model that I fine-tuned on PolyS in Colab.
- `segment.py` — Runs `best.pt` on an image, or runs an OpenCV watershed baseline, and draws colored outlines.
- `measure.py` — Measures area, equivalent circular diameter, and aspect ratio from each mask, converts units if a scale is provided, and flags particles touching the image edge.
- `app.py` — The Streamlit web interface (upload, sliders, overlay, histogram, cumulative curve, table, CSV export).
- `requirements.txt` — Python packages needed to run locally and on Streamlit Cloud (`opencv-python-headless` is used for cloud compatibility).

## Setup

### Run locally

1. Install Python 3.10–3.12 (recommended for PyTorch/Ultralytics compatibility) and open a terminal in this folder.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Start the app:
   ```bash
   streamlit run app.py
   ```

### Deploy on Streamlit Cloud

1. Push this folder (including `best.pt`, `app.py`, `segment.py`, `measure.py`, and `requirements.txt`) to a GitHub repository.
2. On Streamlit Cloud, create a new app pointing to `app.py`.
3. Streamlit Cloud will install the packages from `requirements.txt` automatically.

## How It Works

1. **Segmentation (`segment.py`)**:
   - **YOLOv8-seg (`best.pt`)** finds each particle and creates a pixel mask for it at `imgsz=1024`. You can adjust the confidence threshold with the sidebar slider.
   - **OpenCV Watershed (baseline)** uses grayscale thresholding and a distance transform to separate particles without AI, so you can compare results side by side.
2. **Measurement (`measure.py`)**:
   - **Area**: Number of pixels inside the mask (scaled by `scale²` if a scale is entered).
   - **Equivalent diameter**: Diameter of a circle with the same area as the particle: `2 * sqrt(area / pi)`.
   - **Aspect ratio**: `major_side / minor_side` from the tightest rotated rectangle around the particle (`1.0` = square/circle-like, higher = elongated).
   - **Edge filtering**: Any particle touching the border of the image is flagged with `touches_edge = True`, outlined in orange, and left out of the summary statistics and charts so cut-off particles do not bias the size distribution.
3. **Units**:
   - Until you enter a calibration scale (`µm per pixel`), all sizes are labeled and reported in **pixels (`px` and `px²`)**.
   - There is no default calibration scale built in.
4. **Visualization & Export (`app.py`)**:
   - Displays the outlined overlay, summary metrics (count, edge-excluded count, mean, D10, D50/median, D90), a size histogram, a cumulative curve (% by count), a measurement table, and a CSV download button.
5. **Video handling**:
   - Default mode analyzes a **single selected frame** so particles are not counted repeatedly.
   - Optional sampled-frame mode analyzes multiple frames and displays a warning that tracking is not enabled, so the same particle appearing in multiple frames is counted more than once.
   - **Outlined video** mode processes up to the first 300 frames into a downloadable H.264 MP4 with per-frame bead counts (no total across frames).

## Overlap Flag

- **Overlap flag (`overlapping`)**: Any particle mask that overlaps, or comes within **3 pixels** of, another particle mask is flagged `overlapping = True`.
- **Outline color priority**:
  1. **Orange** — touches the image edge (within 5 px of any border)
  2. **Magenta** — overlapping (or within 3 px of another mask)
  3. **Green** — valid bead counted in statistics
- **Statistics**: Edge-touching and overlapping beads remain visible in the overlay, table, and CSV download, and are counted separately in the UI, but they are excluded from size statistics and charts.

## Limitations

- **No built-in calibration**: You must enter your own microscope calibration (`µm per pixel`) to get physical units.
- **Dataset domain**: `best.pt` was trained on polystyrene beads (OpenCrystalData PolyS). Performance may drop on other particle shapes, materials, lighting, or magnifications.
- **2D projection & overlaps**: Overlapping or heavily clustered particles can still be merged or split incorrectly by either method.
- **Video counting**: Multi-frame video mode does not track unique particle IDs across frames.
- **Out-of-focus beads are not counted**: the training labels cover only in-focus beads, so counts are lower than the total number of beads visible.
-  **Limited testing**: Only 5 sample images were checked by eye; size error was not measured, and overlapping beads are not well covered.

## Model scores (validation set: 164 images, 322 beads, 50 epochs)

| Precision | Recall | Mask mAP50 | Mask mAP50-95 |
|---|---|---|---|
| 0.94 | 0.92 | 0.97 | 0.87 |

These are validation scores on PolyS, not scores on the held-out test
split. Size error was not measured.

## Test results (live app, confidence 0.50)

| Image | Sharp beads | Found | Wrong detections | Note |
|---|---|---|---|---|
| 1.png | 3 | 3 | 0 | 2 counted (184 and 190 px), 1 edge bead excluded |
| 2.png | 2 | 2 | 0 | Both cut by the edge, so no size statistics |
| 5.png | 0 | 0 | 0 | Only blurry shapes, correctly ignored |
| 7.png | 1 | 1 | 0 | Edge bead, excluded from statistics |
| 8.png | 0 | 0 | 0 | Large soft-focus bead not detected |

To reproduce: upload an image from `test_images/` to the live app and set
confidence to 0.50.


## Dataset Credit

Trained on [Standard Polystyrene Microspheres - PolyS](https://www.kaggle.com/datasets/opencrystaldata/standard-polystyrene-microspheres-polys)
by OpenCrystalData, licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The full dataset is not included. A few unmodified sample images (renamed)
are in `test_images/`, shared under the same CC BY-SA 4.0 licence.
