# Particle Size Analyzer — Build Roadmap

Target: Tinkering Lab Winter Projects 2026 submission (deadline **10 Jan 2027**).
One working increment per day. Each day ends with passing tests and a push to `main`.

Status legend: `[x]` done · `[ ]` pending

## Goal

Turn a microscope / optical image (or video) into a **particle size distribution (PSD)**
in seconds instead of 15–30 minutes of manual measurement:
segment every particle → measure it in microns → plot the distribution → export a report.

## Stack

| Part | Choice |
|---|---|
| Classical CV | OpenCV (thresholding, morphology, contours, watershed) |
| Deep learning segmentation | Ultralytics YOLOv8-seg (pre-trained, optionally fine-tuned) |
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
- [ ] **Day 2 (21 Dec):** Package skeleton, synthetic particle image generator (known sizes = ground truth), tests
- [ ] **Day 3 (22 Dec):** Preprocessing: grayscale, denoise, Otsu/adaptive threshold, morphology; tests on synthetic images
- [ ] **Day 4 (23 Dec):** Contour-based detection + measurements (area, equivalent diameter, aspect ratio, circularity); edge-touching particle rejection
- [ ] **Day 5 (24 Dec):** Watershed segmentation for touching/overlapping particles; accuracy test vs ground truth
- [ ] **Day 6 (25 Dec):** Calibration module (pixels → µm) + PSD statistics (D10/D50/D90, span, histogram bins)

### Week 2 — Deep learning + dashboard
- [ ] **Day 7 (26 Dec):** Pick an open microscopy/particle dataset (Roboflow Universe); data loader + licence notes
- [ ] **Day 8 (27 Dec):** YOLOv8-seg inference backend behind the same interface as the classical backend
- [ ] **Day 9 (28 Dec):** Compare classical vs YOLO on the dataset (count error, size error); results table
- [ ] **Day 10 (29 Dec):** Streamlit app: upload image, choose backend, segmented overlay
- [ ] **Day 11 (30 Dec):** Streamlit: calibration input, live PSD histogram + cumulative curve, stats panel
- [ ] **Day 12 (31 Dec):** CSV export + one-page PDF/HTML report

### Week 3 — Real-time + polish
- [ ] **Day 13 (1 Jan):** Video / webcam stream mode (frame sampling, running PSD)
- [ ] **Day 14 (2 Jan):** Test on 5–10 diverse images (noisy, overlapping, low contrast); document limitations
- [ ] **Day 15 (3 Jan):** Performance pass (image downscaling, caching), error handling
- [ ] **Day 16 (4 Jan):** Deploy to Streamlit Community Cloud
- [ ] **Day 17 (5 Jan):** README written as a client report: problem, method, validation, limitations
- [ ] **Day 18 (6 Jan):** Walkthrough doc final pass + demo script
- [ ] **Day 19 (7–8 Jan):** Buffer / final fixes
- [ ] **Day 20 (9 Jan):** Record 2-minute demo video; submit
