# Real-Time CV Object & Particle Analyzer

A modular, real-time computer vision pipeline in Python, OpenCV, and NumPy for detecting, separating, measuring, tracking, and characterizing particles and objects across live camera feeds, video streams, and batch imagery at >= 30 FPS (720p on CPU).

## Problem Overview

Optical particle and object sizing in laboratory, conveyor, and flow-imaging setups faces four practical failure modes when built on naive single-frame thresholding:

1. **Non-uniform illumination and background drift** shift apparent particle boundaries under global thresholds.
2. **Touching or clustered particles** merge into single oversized blobs unless separated geometrically.
3. **Border-intersecting particles** are partially clipped by the camera field of view and bias size distributions downward.
4. **Moving particles in continuous flow** appear across multiple consecutive frames and inflate counts unless tracked with persistent IDs.

This project addresses all four issues in a lightweight, deterministic pipeline built from first principles using Python standard library, OpenCV (`cv2`), and NumPy (`numpy`).

## Proposed Methodology & Pipeline

```text
Frame Source ──► Spatial Calibration ──► Preprocessing ──► Segmentation & Border Filter
                                                                     │
HUD / CSV / JSON ◄── PSD & Shape Stats ◄── Multi-Frame Tracker ◄── Watershed & Metrology
```

1. **Frame Ingestion & Spatial Scale Calibration**
   - Unified stream reader supporting live webcams, video files, image directories, and a seeded synthetic particle-flow generator with analytical ground truth.
   - Physical unit scaling (`px`, `um`, `mm`) via manual pixel pitch, known-dimension reference object, or automatic `cv2.aruco` fiducial marker detection.
2. **Preprocessing & Illumination Leveling**
   - Grayscale conversion, Gaussian flat-field / morphological top-hat illumination normalization, cached CLAHE local contrast enhancement, denoising, and optional background subtraction for moving streams.
3. **Segmentation & Touching-Particle Separation**
   - Otsu, adaptive, or fixed thresholding with brightfield/darkfield polarity support, hole filling, and morphological speckle cleanup.
   - Connected-component border filtering to discard truncated edge objects.
   - Euclidean distance-transform (`cv2.distanceTransform`) peak seeding with `cv2.watershed` to split touching particles while preserving single elongated objects.
4. **Particle Metrology & Shape Descriptors**
   - Per-particle area, perimeter, centroid, equivalent circular diameter ($D_{\text{eq}} = \sqrt{4A/\pi}$), minimum-area rotated bounding box, and vectorized convex-hull rotating-calipers min/max Feret diameters.
   - Shape descriptors: circularity ($4\pi A / P^2$), aspect ratio, solidity ($A / A_{\text{hull}}$), and convexity ($P_{\text{hull}} / P$), with rule-based shape classification (`spherical`, `elongated`, `angular`, `irregular`).
5. **Multi-Frame Tracking & Deduplicated Counting**
   - Velocity-predicted centroid, size-ratio, and bounding-box IoU matching (exact Hungarian assignment with sorted greedy fallback at high particle counts) so each moving particle is counted once using its smoothed physical size.
6. **Particle Size Distribution (PSD), Live HUD & Data Export**
   - Number- and volume-weighted ($D^3$) percentiles ($D_{10}$, $D_{50}$, $D_{90}$), span $(D_{90} - D_{10}) / D_{50}$, mean, standard deviation, and linear/logarithmic histograms.
   - Low-overhead OpenCV HUD (color-coded contours, track IDs, embedded live PSD bar chart, FPS and stage-latency telemetry, keyboard/trackbar controls) plus headless batch CLI, annotated video recording, streaming CSV logs, and summary JSON output.

## Planned Architecture

```text
src/particle_analyzer/
├── models.py        # Core frame, calibration, particle, track, PSD & timing dataclasses
├── config.py        # Typed stage configurations & JSON serialization
├── units.py         # Physical unit conversion & formatting (px, um, mm)
├── shapes.py        # Shape descriptor formulas, classification & filters
├── synthetic.py     # Seeded synthetic particle stream & ground-truth generator
├── ingest.py        # Webcam, video file, image directory & synthetic sources
├── calibration.py   # Manual, reference-object & ArUco scale calibration
├── preprocess.py    # Illumination leveling, CLAHE, denoising & background subtraction
├── segment.py       # Thresholding, morphology cleanup & border-particle rejection
├── watershed.py     # Distance-transform peak detection & watershed separation
├── feret.py         # Vectorized convex-hull min/max Feret & rotated rect geometry
├── measure.py       # Contour feature extraction & calibrated dimensions
├── tracker.py       # Multi-frame tracker for deduplicated flow counting
├── stats.py         # D10/D50/D90, span, histograms & shape distribution analytics
├── pipeline.py      # End-to-end frame orchestrator & per-stage latency profiler
├── hud.py           # Real-time OpenCV overlay, live PSD chart & interactive controls
├── export.py        # Streaming CSV particle/track logger & summary JSON writer
├── recorder.py      # Annotated video & frame/JSON snapshot recorder
└── cli.py           # Unified interactive, headless batch & benchmark CLI
```

## Target Milestones & Verification Goals

- **Phase 1 (Foundation, Ingestion & Calibration)**: Typed data contracts, JSON configs, deterministic synthetic ground-truth generator, unified media ingestion, and physical/ArUco calibration.
- **Phase 2 (Segmentation & Metrology)**: Illumination normalization, binary segmentation with border rejection, watershed separation for touching clusters, and exact convex-hull Feret + shape measurements.
- **Phase 3 (Tracking, PSD & Interfaces)**: Multi-frame flow tracker, number/volume PSD engine, interactive OpenCV HUD, streaming CSV/JSON export, annotated recording, and CLI.
- **Phase 4 (Testing, Optimization & Docs)**: Adversarial edge-case and metrology-accuracy test suite (`< 3%` $D_{50}$ error, `>= 97%` flow count accuracy), CPU latency profiling (`>= 30 FPS` at $1280 \times 720$), and complete user/architecture documentation.

## License & AI Assistance Disclosure

- **License**: Released under the **GNU General Public License v3.0** (`GPL-3.0-only`). See [LICENSE](LICENSE) for full terms.
- **AI Assistance Disclosure**: AI coding assistants are used during design exploration, code scaffolding, and test authoring. All algorithms and implementations are original GPL-3.0-compatible code reviewed and validated against deterministic geometric, edge-case, and real-time throughput tests.
