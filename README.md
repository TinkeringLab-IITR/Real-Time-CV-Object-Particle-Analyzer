<p align="center">
  <img src="docs/assets/banner.jpg" alt="Micra: every particle, measured live" width="100%">
</p>

<h1 align="center">Micra</h1>

<p align="center">
  <b>Real-time particle segmentation and size analysis for microscope images and video, running entirely in the browser.</b>
</p>

<p align="center">
  <a href="https://micra-two.vercel.app"><img src="https://img.shields.io/badge/live%20app-micra--two.vercel.app-5eead4?style=for-the-badge" alt="Live app"></a>
  <img src="https://img.shields.io/badge/test%20F1-0.946-7dd3fc?style=for-the-badge" alt="Test F1 0.946">
  <img src="https://img.shields.io/badge/size%20error-%E2%89%A4%202.6%25-c4b5fd?style=for-the-badge" alt="Median size error at most 2.6 percent">
</p>

<p align="center">
  <a href="https://micra-two.vercel.app"><b>Open the app</b></a> ·
  <a href="#results">Results</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#run-it">Run it</a> ·
  <a href="#limitations">Limitations</a> ·
  <a href="web/README.md">Web app details</a>
</p>

---

Micra finds every particle in a microscope image or video, outlines it, measures it in microns and builds the particle size distribution (PSD) as frames arrive. A YOLOv8 segmentation model fine-tuned on polystyrene microspheres does the outlining. The measuring, filtering, calibration and statistics are this project's own code.

It comes in two parts that share one method:

| Part | What it is | Where |
| :--- | :--- | :--- |
| **Python pipeline** | Data preparation, an OpenCV baseline, model fine-tuning, evaluation and a command-line tool | [`src/particles.py`](src/particles.py), [`notebooks/`](notebooks) |
| **Web app** | The same pipeline running on the viewer's own device, for images, video files and a live microscope camera | [`web/`](web), live at **https://micra-two.vercel.app** |

The browser version is checked against the Python version: a self-test in the app runs nine sample frames through both models and compares every measured particle with the Python reference (18 of 18 checks match).

Built for the **Tinkering Lab IITR Winter Projects 2026** (Real-Time CV Object & Particle Size Analyzer).

<p align="center">
  <img src="docs/assets/hero.jpg" alt="Micra landing page: the name drawn as a swarm of beads, a round eyepiece showing a test frame with five beads outlined" width="100%">
</p>

## What it does

- **Images, video or a live camera.** Drop in microscope images, play a video file, or point it at a microscope camera. Every frame is analysed as it arrives.
- **Outlines and sizes every particle.** Area, equal-area diameter (µm), aspect ratio and confidence for each particle, colour-coded by size, with a scale bar.
- **Live size distribution.** Histogram, cumulative curve, D10 / D50 / D90, mean and standard deviation, per frame or over the whole session.
- **Fair counts.** Particles cut by the frame border are left out; large particles are weighted up because they are cut more often (Miles–Lantuéjoul correction); in video, particles that have not moved are not counted twice.
- **Export.** One CSV of every particle, one CSV of the distribution, and the annotated frame as an image.
- **Private by design.** The model runs in the browser on the GPU (WebGPU, falling back to WebAssembly). No image, video or camera frame leaves the device.

<table>
  <tr>
    <td width="50%"><img src="docs/assets/studio_images.jpg" alt="Studio with two large beads outlined and sized at 426 and 382 microns, with the size distribution and the particle table"></td>
    <td width="50%"><img src="docs/assets/studio_video.jpg" alt="Studio analysing a video: a 297 micron bead outlined, 30 particles measured so far, the distribution growing"></td>
  </tr>
  <tr>
    <td align="center"><sub>An image: each bead outlined, sized in microns and listed</sub></td>
    <td align="center"><sub>A video: the distribution builds frame by frame</sub></td>
  </tr>
</table>

## Results

Dataset: **PolyS**, polystyrene beads of known size (150 / 300 / 400 / 500 µm). Images are split by folder, so no folder appears in two splits. The test folders were not used for any choice of setting.

| Measure | Result | Source |
| :--- | :--- | :--- |
| Object F1 on test, IoU ≥ 0.5, app model | **0.946** (precision 0.994, recall 0.903; 343 of 380 beads) | notebook 10 |
| Same, benchmark model | 0.930 | notebook 05 |
| Same, OpenCV threshold + watershed pipeline | 0.703 (213 of 380 beads) | notebook 05 |
| Median diameter against nominal size, test | −0.3 % (150 µm), +2.6 % (300 µm), +1.3 % (400 µm); +3.7 % for 500 µm on a single bead | notebook 10 |
| Count per image against annotation | test 345 vs 380 (−9.2 %), 87 % of images exact; val 193 vs 187 (+3.2 %), 92 % exact | notebook 13 |
| Touching beads found (49 beads) | model 78 %, OpenCV pipeline 31 % | notebook 13 |
| Validation F1 under lighting changes, worst case | app model 0.930, benchmark model 0.875 | notebook 09 |
| Browser pipeline against the PyTorch pipeline, val F1 | 0.945 vs 0.942 (app model) | notebook 11 |

In short: the fine-tuned model finds **61 % more particles** than a tuned classical OpenCV pipeline (343 against 213 of 380), and sizes them within a few percent of the true bead size.

The annotations are incomplete: in the error analysis on validation (notebook 06, benchmark model), 7 of 9 unmatched detections were sharp beads with no annotation. The precision and count figures are therefore, if anything, pessimistic.

Two fine-tuned models are included. The **app model** (the default) was trained with extra brightness, contrast, noise and blur augmentation, and holds up better when the lighting changes. The **benchmark model** scores slightly higher on clean validation frames (0.955 against 0.942). Both can be chosen in the app's settings.

<p align="center">
  <img src="data/processed/diverse_13.png" alt="Ten test samples: annotated beads in green, model output in magenta" width="100%">
</p>
<p align="center"><sub>Ten samples chosen by fixed rules (notebook 13): four bead sizes, touching beads, added noise, darkening, a frame with only out-of-focus beads, and the worst case.</sub></p>

## How it works

<p align="center">
  <img src="docs/assets/how_it_works.jpg" alt="The How it works section of the app, at the Segment step" width="100%">
</p>

1. **Capture.** An image, a video frame or a camera frame is converted to grayscale.
2. **Clean.** Sensor noise is estimated on every frame; only frames clearly noisier than the training images are smoothed.
3. **Segment.** A YOLOv8n-seg model, fine-tuned on one class (`particle`), outlines every sharp particle and leaves blurred ones alone.
4. **Filter.** Particles cut by the frame border, and specks under 400 px, are not measured.
5. **Measure.** For each mask: area, equal-area diameter, aspect ratio, circularity. Pixels become microns with a scale fitted on the training folders, whose bead sizes are known.
6. **Distribute.** Each particle is weighted by its chance of fitting in the frame (Miles–Lantuéjoul edge correction, checked by simulation in notebook 12), then the histogram, cumulative curve and D10 / D50 / D90 are updated.

The OpenCV baseline (background removal, focus filter, hole filling, watershed, shape filter) lives in the same module and is what the model is compared with.

### Tech stack

| Layer | Tools |
| :--- | :--- |
| Training and evaluation | Python, PyTorch, Ultralytics YOLOv8n-seg, OpenCV, NumPy, pandas, Jupyter; training on a free Kaggle GPU |
| Browser inference | ONNX Runtime Web (WebGPU, multi-threaded WebAssembly fallback) in a Web Worker |
| Web app | Vite, React 19, TypeScript, Tailwind CSS 4, three.js / React Three Fiber, Motion |
| Hosting | Vercel (static files only; no server-side code) |

## Run it

### Use it online

Open **https://micra-two.vercel.app**, press **Start live demo**, or drop your own microscope images or a video anywhere on the page. A recent Chrome or Edge uses the GPU; other browsers fall back to the CPU.

### Python pipeline (no dataset needed)

```bash
pip install -r requirements.txt
python -m src.particles "web/public/samples/*.png" --out output
```

This writes one overlay image per input, `particles.csv`, `psd.csv` and `psd.png` to `output/`. Options: `--model app|lab`, `--um-per-px` for another microscope, `--no-edge-correction`. [`notebooks/14_python_pipeline.ipynb`](notebooks/14_python_pipeline.ipynb) walks through the same steps.

Tested with Python 3.13 on Windows.

### Web app

```bash
cd web
npm install
npm run dev
```

Open http://localhost:5173. Build, deployment and the app's internals are described in [`web/README.md`](web/README.md).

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
video/               source of the launch / demo video (Remotion); see video/README.md
docs/assets/         pictures used in this README
requirements.txt     Python package versions the notebooks were run with
```

## Limitations

- **Microscope images of this kind only.** The models were trained on dark, sharp spheres on a bright field. On everyday photos or a webcam scene they miss real objects and report false ones.
- **Sharp particles only.** Out-of-focus particles are ignored, as in the annotations. The particle count is a count of measured particles, not a concentration.
- **Frame border.** Particles cut by the border, or within a few pixels of it, are skipped. On the test frames this accounts for most of the 9 % undercount.
- **Large particles.** At this magnification a 500 µm bead rarely fits in the frame, so few are measured, and the size accuracy for that size rests on very few beads.
- **Scale.** The default µm per pixel belongs to the PolyS microscope. Any other setup needs calibration with particles of known size; the app can calibrate from beads of a known size.
- **One dataset.** Robustness was tested on synthetic distortions of PolyS frames, not on images from another microscope.
- **Video.** A particle that moves is measured again in every frame in which it appears; only particles that have not moved are skipped. The video count is therefore not a number of distinct particles.
- **Edge correction** was verified by simulation only, because each PolyS folder holds a single bead size.

## Changes from the proposal

The proposal planned a Streamlit dashboard. The app was built as a browser application instead: the model runs on the viewer's device with ONNX Runtime Web, so video and live camera frames are analysed without uploading them, and the site is hosted as static files. The Python pipeline remains and is the reference the browser version is checked against (notebook 11 and the app's self-test).

## Data, models and licences

- **Dataset:** PolyS – Standard Polystyrene Microspheres, OpenCrystalData, CC BY-SA 4.0 (https://www.kaggle.com/datasets/opencrystaldata/standard-polystyrene-microspheres-polys). 2,300 grayscale images (1360 × 1024) in 23 folders; 1,087 images carry annotations for 2,152 in-focus beads. The dataset itself is not stored here. The sample frames in `web/public/samples`, the tables in `data/processed` and the microscope frames in the pictures are derived from it and shared under the same licence.
- **Model:** Ultralytics YOLOv8n-seg, released by Ultralytics under AGPL-3.0. The weights in `models/` and `web/public/models/` are fine-tuned from its pretrained weights for this project.
- **Inference in the browser:** ONNX Runtime Web (MIT).
- **Launch video:** made with Remotion (free for individuals under the Remotion licence); music and sound effects are synthesised by `video/audio/make_audio.py`.
- **Repository licence:** GPL-3.0, see [`LICENSE`](LICENSE).
- **Own work:** the pipeline code, notebooks, evaluation, the web app and the launch video.
