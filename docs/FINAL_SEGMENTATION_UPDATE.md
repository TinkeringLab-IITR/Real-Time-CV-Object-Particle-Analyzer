# Consolidated segmentation update

## Install

From the project root in the activated virtual environment, extract the update ZIP into the project root, then run:

```powershell
python -m pip install -r requirements-advanced.txt
python -m unittest discover -s tests -p "test_*.py" -v
streamlit run app.py
```

For deployment, ensure the existing requirements.txt contains `scikit-image==0.26.0`. The update does not replace your original requirements.txt, synthetic datasets, real microscopy datasets, Git configuration, previous validation outputs or existing benchmark.

## What changed

- Traditional contours and relative-seed Watershed remain available with their original defaults.
- Threshold smoothing is adjustable. Zero preserves the original 5×5 Gaussian blur.
- Automatic polarity estimates the background from the image border; it is optional and can be overridden manually.
- Local-peak Watershed uses prominent distance-transform maxima and separates objects inside the foreground mask. The app starts this method with 2.5 px smoothing, mask repair enabled, and 3 px seed prominence.
- Edge-based Watershed uses a blurred image's Sobel gradient, Canny boundaries, distance-transform markers, and gradient-based watershed. A candidate must have the selected minimum fraction of its visible perimeter within a 2-pixel neighborhood of detected Canny edges. This helps reject some unsupported partitions, but is not a reliable classifier of particle versus background. The default edge settings are sigma 2.5 px, prominence 4 px, gradient quantile 0.9, boundary support 0.7. It ignores polarity, threshold method, threshold smoothing, and hole repair; optional CLAHE remains available. Its displayed mask contains accepted candidates, not the Canny edge map.
- Flat images return no objects rather than treating an entirely dark frame as foreground.
- Image mode, video frame sampling, ROI, calibration, number-based PSD, CSV exports, boundary/shape warnings and the old threshold comparison are preserved.
- Accuracy Lab and the method comparison include all four algorithms. Accuracy Lab still uses its existing synthetic centroid-matching metric; it should not be compared directly to EMPS IoU matching.
- The four-way app comparison shares applicable current controls; the final benchmark uses explicitly frozen profiles instead.

## Development evaluation

The eight images initially selected from the published EMPS test split were inspected during development. They are therefore no longer independent validation data. The exact same original IoU threshold (0.5), maximum one-to-one matching, reference maps, minimum predicted area (50 px²), and automatic polarity heuristic are used by the consolidated benchmark. No image ID–specific settings or oracle selection are used. The edge method does not need a polarity.

| Frozen profile | TP | FP | FN | Precision (%) | Recall (%) | F1 (%) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline Otsu | 15 | 470 | 423 | 3.09 | 3.42 | 3.25 |
| Baseline adaptive | 2 | 1585 | 436 | 0.13 | 0.46 | 0.20 |
| Local-peak Watershed | 120 | 82 | 318 | 59.41 | 27.40 | 37.50 |
| Edge-based Watershed | 388 | 293 | 50 | 56.98 | 88.58 | 69.35 |

The earlier exploratory local-peak score of 51.97% used a manual polarity correction on one input. It is not comparable to the fixed automatic profile without that correction.

The edge profile matched 155 of 159 reference objects on one dense image with 6 unmatched detections, but produced no correct matches on three sparse or highly textured images. The local-peak profile missed the two densest images with the fixed settings. Strong texture and noise can cause oversegmentation; some unequal overlapping particles remain merged. Neither method guarantees correct particle counts or sizes. Warning colors and the boundary-support metric are aids, not ground-truth accuracy. Severe overlap, low contrast, borders, scale annotations and real hollow particles remain challenging. Hole repair is inappropriate for particles with genuine hollow geometry.

## Freeze and evaluate once

The update is intentionally a fixed classical CV release candidate, not an endless tuning cycle. Do not choose thresholds or methods using the holdout reference labels. The four fixed profiles are evaluated separately (there is no automatic per-image algorithm selection).

The original eight images are development inputs. IDs 9–16 (next eight entries in the published split) were reserved before running this release's holdout evaluation, which has **not** been executed in the development environment. The small sample cannot certify universal accuracy.

From the project root, the following single command downloads the required images and integer instance maps if absent and evaluates all four profiles:

```powershell
python -m src.final_benchmark --split holdout --download
```

The script checks the first 16 published test IDs against the frozen list. Results are saved under `outputs/emps_validation/final_results/holdout`, separate from old benchmark outputs. It records input hashes, operating points, selected polarity, versions, precision/recall/F1, per-image and aggregate scores, matched IoU, matched diameter error and timings.

For reproducing development scores with the downloaded first eight:

```powershell
python -m src.final_benchmark --split development
```

If holdout accuracy is low, report that limit honestly rather than repeatedly tuning on those images. Another round of research is appropriate only if a higher accuracy requirement is explicitly set. For a later independent benchmark, use a disjoint larger sample. The present app is a classical CV measurement prototype, not a validated instrument.

## Tests

28 automated tests passed in the development environment (19 original, 9 new). Tests cover blank images, clean and overlapping particles, noise handling for the local-peak method, both polarities, edge method independence, accepted mask consistency, clipped contours and calibrated units, invalid settings and frozen holdout IDs. Real-image development scores were reproduced from the supplied eight pairs without per-image overrides.

The EMPS dataset is from B. Yildirim and J. M. Cole, *Bayesian Particle Instance Segmentation for Electron Microscopy Image Quantification*, J. Chem. Inf. Model. (2021), DOI 10.1021/acs.jcim.0c01455. Source: https://github.com/by256/emps. The dataset is downloaded locally and is not included in the ZIP.
