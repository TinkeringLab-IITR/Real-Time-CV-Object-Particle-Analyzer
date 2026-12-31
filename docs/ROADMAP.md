# Particle Size Analyzer — Build Roadmap

Target: Tinkering Lab Winter Projects 2026 submission (deadline **4 Jan 2027**).
Two working increments per day (deadline moved earlier). Each day ends with passing tests and a push to `main`.

Status legend: `[x]` done · `[ ]` pending

## Goal

Turn a microscope / optical image (or video) into a **particle size distribution (PSD)**
in seconds instead of 15–30 minutes of manual measurement:
segment every particle → measure it in microns → plot the distribution → export a report.

## Stack

| Part | Choice |
|---|---|
| Classical CV | OpenCV (thresholding, morphology, contours, watershed) |
| Deep learning segmentation | YOLOv8-seg (fine-tuned with Ultralytics, run with ONNX Runtime) |
| Numerics / stats | NumPy, pandas, SciPy |
| Plots | Plotly |
| App | Streamlit (deployed on Streamlit Community Cloud) |
| Tests / CI | pytest + GitHub Actions |

## Physics notes that make this project stronger

- **Calibration:** pixel → micron scale from a known scale bar or stage micrometer; report the uncertainty it adds.
- **Equivalent circular diameter:** `d = 2·√(A/π)`, the standard size measure for irregular particles.
- **PSD statistics:** D10 / D50 / D90 percentiles and span `(D90 − D10)/D50`, number-weighted vs volume-weighted.
- **Validation:** compare automatic sizes with manual measurements and with synthetic images of known size (ground truth).

## Day-by-day plan

### Week 1 — Classical pipeline
- [x] **Day 1 (14 Dec):** Repo setup, roadmap
- [x] **Day 2 (19 Dec):** Package skeleton, synthetic particle image generator (known sizes = ground truth), tests
- [x] **Day 3 (19 Dec):** Preprocessing: grayscale, denoise, Otsu/adaptive threshold, morphology; tests on synthetic images
- [x] **Day 4 (20 Dec):** Particle detection + measurements (area, equivalent diameter, aspect ratio, circularity); edge-touching particle rejection
- [x] **Day 5 (20 Dec):** Watershed segmentation for touching/overlapping particles; accuracy test vs ground truth
- [x] **Day 6 (21 Dec):** Calibration module (pixels → µm) + PSD statistics (D10/D50/D90, span, histogram bins)

### Week 2 — Deep learning + dashboard
- [x] **Day 7 (21 Dec):** Pick an open microscopy/particle dataset (Roboflow Universe); data loader + licence notes (dataset: particleSegmentation, SEM metal powders, CC BY 4.0, 127 photos, 7086 outlines; see docs/DATASET.md)
- [x] **Day 8 (22 Dec):** YOLOv8-seg inference backend behind the same interface as the classical backend
- [x] **Day 9 (22 Dec):** Compare classical vs YOLO on the dataset (count error, size error); results table
- [x] **Day 10 (23 Dec):** Streamlit app: upload image, choose backend, segmented overlay
- [x] **Day 11 (23 Dec):** Streamlit: calibration input, live PSD histogram + cumulative curve, stats panel
- [x] **Day 12 (24 Dec):** CSV export + one-page PDF/HTML report. Decision: a one-page PDF (easy to email or print), with the outlined photo, the size chart, the D10/D50/D90 table with uncertainty, and the settings used. No HTML version

### Week 3 — Real-time + polish
- [x] **Day 13 (24 Dec):** Video / webcam stream mode (frame sampling, running PSD)
- [x] **Day 14 (25 Dec):** Test on 5–10 diverse images (noisy, overlapping, low contrast); document limitations. Ten kinds: seven drawn, three real SEM photos
- [x] **Day 15 (25 Dec):** Performance pass (image downscaling, caching), error handling
- [x] **Day 16 (26 Dec):** Deploy to Streamlit Community Cloud. Done early, on 24 Dec: https://particle-size-analyzer.streamlit.app (both methods; YOLO runs with ONNX Runtime since 25 Dec)
- [x] **Day 17 (26 Dec):** README written as a client report: problem, method, validation, limitations. With two new checks: D10/D50/D90 on real photos, and whether the ± is honest
- [x] **Day 18 (27 Dec):** Walkthrough doc final pass + demo script. The script is docs/DEMO_SCRIPT.md, and a test checks its numbers
- [x] **Day 19 (28 Dec):** Buffer / final fixes (28–31 Dec). 28 Dec: phone photos are turned the right way up, and very small areas are no longer shown as 0. Also: long videos need far less memory and say when they were cut short, two videos with the same name are kept apart, and stuck camera pixels no longer spoil 16-bit photos. 29 Dec: 32-bit TIFF photos, as ImageJ saves them, can be opened. 30 Dec: a black frame or the black around an eyepiece view no longer spoils the sizes, small scales are shown as typed, and the video page says when a result belongs to other settings or a file has no pictures. Also: 16-bit and 32-bit colour TIFFs that store one colour after the other are read correctly, and the 40 megapixel limit holds for every kind of TIFF. 30 Dec: 16-bit and 32-bit TIFFs in which 0 means white no longer open as a negative
  - The final pull request (Particle Analyzer #32) has been open since 30 Dec and is waiting for review, so from now on only real bugs
    are fixed. The live app was checked after the fixes of 30 Dec.
  - Finished on 31 Dec. The demo video shows this version, so the code stays as it is until the submission. Changes that a mentor
    asks for are made in Vaibhav's main chat.
- [ ] **Day 20 (3 Jan):** Record 2-minute demo video; submit before the 4 Jan deadline
  - Vaibhav records the voice. The screen recording is made with Claude, on a local copy of the app with demo data, and the video
    says so.
