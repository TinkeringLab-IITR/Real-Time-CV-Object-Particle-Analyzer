# Real-Time CV Object & Particle Size Analyzer

A tool that finds particles in microscope images or video, measures each one (area, equal-area diameter, aspect ratio) and builds a live particle size distribution (PSD) with CSV export.

It has two parts that share one method:

- **Python pipeline** (`src/particles.py`, notebooks): data preparation, an OpenCV baseline, YOLOv8n-seg fine-tuning, evaluation, and a command-line tool.
- **Web app — Micra** (`web/`): the same pipeline running in the browser on the viewer's own device, for images, video files and a live microscope camera.

**Live app:** https://micra-two.vercel.app

Built for the Tinkering Lab IITR Winter Projects 2026.

| | |
| :--- | :--- |
| Live app | not deployed yet |
| Demo video | to be added |

## Results

Dataset: PolyS (polystyrene beads of known size, 150 / 300 / 400 / 500 µm). Folders are split so that no folder appears in two splits. The test folders were not used for any choice of setting.

| Measure | Result | Source |
| :--- | :--- | :--- |
| Object F1 on test, IoU ≥ 0.5, app model | **0.946** (precision 0.994, recall 0.903; 343 of 380 beads) | notebook 10 |
| Same, benchmark model | 0.930 | notebook 05 |
| Same, OpenCV threshold + watershed pipeline | 0.703 (213 of 380 beads) | notebook 05 |
| Median diameter against nominal size, test | −0.3% (150 µm), +2.6% (300 µm), +1.3% (400 µm); +3.7% for 500 µm on a single bead | notebook 10 |
| Count per image against annotation | test 345 vs 380 (−9.2%), 87% of images exact; val 193 vs 187 (+3.2%), 92% exact | notebook 13 |
| Touching beads found (49 beads) | model 78%, OpenCV pipeline 31% | notebook 13 |
| Validation F1 under lighting changes, worst case | app model 0.930, benchmark model 0.875 | notebook 09 |
| Browser pipeline against the PyTorch pipeline, val F1 | 0.945 vs 0.942 (app model) | notebook 11 |

The annotations are incomplete: in the error analysis on validation (notebook 06, benchmark model), 7 of 9 unmatched detections were sharp beads with no annotation, so the precision and count figures are, if anything, pessimistic.

Two fine-tuned models are included. The **app model** was trained with extra brightness, contrast, noise and blur augmentation and holds up better when lighting changes. The **benchmark model** scores slightly higher on clean validation frames (0.955 against 0.942).

![Ten test samples: annotated beads in green, model output in magenta](data/processed/diverse_13.png)

*Ten samples chosen by fixed rules (notebook 13): four bead sizes, touching beads, added noise, darkening, a frame with only out-of-focus beads, and the worst case.*

## How it works

1. **Grayscale and denoise.** A frame is smoothed only if it is clearly noisier than the training images.
2. **Segmentation.** A YOLOv8n-seg model, fine-tuned on one class (`particle`), outlines every sharp particle.
3. **Measurement.** For each mask: area, equal-area diameter, aspect ratio, circularity.
4. **Filtering.** Particles cut by the frame border and specks under 400 px are not measured.
5. **Calibration.** Pixels are converted to microns with a scale fitted on the training folders (known bead sizes).
6. **Edge correction.** Large particles are cut by the border more often, so each measured particle is weighted by its chance of fitting in the frame (Miles–Lantuéjoul; checked by simulation in notebook 12).
7. **Distribution.** Histogram, cumulative curve, D10 / D50 / D90, mean and SD, per frame or over a session.

The OpenCV baseline (background removal, focus filter, hole filling, watershed, shape filter) is in the same module and is what the model is compared with.

## Run it

### Python pipeline (no dataset needed)

```bash
pip install -r requirements.txt
python -m src.particles "web/public/samples/*.png" --out output
```

This writes one overlay image per input, `particles.csv`, `psd.csv` and `psd.png` to `output/`. Options: `--model app|lab`, `--um-per-px` for another microscope, `--no-edge-correction`. `notebooks/14_python_pipeline.ipynb` walks through the same steps.

Tested with Python 3.13 on Windows.

### Web app

```bash
cd web
npm install
npm run dev
```

Open http://localhost:5173. Details are in [`web/README.md`](web/README.md).

### Notebooks

Notebooks 01–13 and 15 read the dataset. Download PolyS and unpack it so that `data/polys/PolyS.json` and `data/polys/PolyS/<folder>/*.png` exist. Notebooks 05, 09 and 10 also read intermediate checkpoints of the training runs that are not stored here; their saved outputs show the results.

| Notebook | Content |
| :--- | :--- |
| 01 | Image index, annotation check, folder-level train / val / test split |
| 02 | Background removal and focus filter |
| 03 | OpenCV detection (watershed, shape filter) and the µm-per-pixel scale |
| 04, 04b–04e | YOLO dataset, CPU smoke test, GPU training, hyper-parameter searches, photometric augmentation |
| 05 | Model selection on validation, then the single test run against the OpenCV pipeline |
| 06 | Error analysis on validation: missed beads, confidence threshold, calibration |
| 07, 08 | Robustness: video compression, blur, resolution, noise, exposure |
| 09, 10 | Comparison of the augmented models on validation; settings and test result of the app model |
| 11 | ONNX export and the reference for the browser pipeline |
| 12 | Simulation check of the edge correction |
| 13 | Count accuracy, touching beads, ten diverse samples, limitations |
| 14 | The Python pipeline end to end |
| 15 | Sample frames and self-test reference for the web app |
| 16 | Pictures of each pipeline step for the web page |

## Repository layout

```
src/particles.py     shared pipeline code and the command-line tool
notebooks/           one notebook per stage, with saved outputs
models/              the two fine-tuned weights and result tables of the training runs
data/processed/      small result files written by the notebooks
web/                 browser app (Vite, React, TypeScript, ONNX Runtime Web)
requirements.txt     Python package versions the notebooks were run with
```

## Limitations

- **Microscope images of this kind only.** The models were trained on dark, sharp spheres on a bright field. On everyday photos or a webcam scene they miss real objects and report false ones.
- **Sharp particles only.** Out-of-focus particles are ignored, as in the annotations. The particle count is a count of measured particles, not a concentration.
- **Frame border.** Particles cut by the border, or within a few pixels of it, are skipped. On the test frames this accounts for most of the 9% undercount.
- **Large particles.** At this magnification a 500 µm bead rarely fits in the frame, so few are measured, and the size accuracy for that size rests on very few beads.
- **Scale.** The default µm per pixel belongs to the PolyS microscope. Any other setup needs calibration with particles of known size.
- **One dataset.** Robustness was tested on synthetic distortions of PolyS frames, not on images from another microscope.
- **Video.** A particle is measured again in every frame in which it appears.
- **Edge correction** was verified by simulation only, because each PolyS folder holds a single bead size.

## Changes from the proposal

The proposal planned a Streamlit dashboard. The app was built as a browser application instead: the model runs on the viewer's device with ONNX Runtime Web, so video and live camera frames are analysed without uploading them, and the site can be hosted as static files. The Python pipeline remains and is the reference the browser version is checked against (notebook 11 and the app's self-test).

## Data, models and licences

- **Dataset:** PolyS – Standard Polystyrene Microspheres, OpenCrystalData, CC BY-SA 4.0 (https://www.kaggle.com/datasets/opencrystaldata/standard-polystyrene-microspheres-polys). 2,300 grayscale images (1360 × 1024) in 23 folders; 1,087 images carry annotations for 2,152 in-focus beads. The dataset itself is not stored here. The sample frames in `web/public/samples` and the tables in `data/processed` are derived from it and shared under the same licence.
- **Model:** Ultralytics YOLOv8n-seg, released by Ultralytics under AGPL-3.0. The weights in `models/` and `web/public/models/` are fine-tuned from its pretrained weights for this project.
- **Inference in the browser:** ONNX Runtime Web (MIT).
- **Repository licence:** GPL-3.0, see `LICENSE`.
- **Own work:** the pipeline code, notebooks, evaluation and the web app.
