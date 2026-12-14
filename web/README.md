# Micra — web app

Live: https://micra-two.vercel.app

Real-time particle segmentation and size analysis that runs entirely in the browser. A YOLOv8n-seg model fine-tuned on the PolyS dataset is executed with ONNX Runtime Web (WebGPU when available, multi-threaded WebAssembly otherwise). Frames never leave the user's device.

## Features
- Sources: demo stream of PolyS frames, image files (multi-select or drag and drop), video files, and a live microscope camera (with a camera picker when several are connected).
- Per particle: area, equal-area diameter, aspect ratio, confidence; edge-cut particles are shown but not measured.
- Live number-based particle size distribution with D10 / D50 / D90, mean and SD, for the current frame or the whole session.
- Edge correction (on by default): each particle is weighted by its chance of fitting inside the frame border, so large particles are not under-counted.
- CSV export of all measured particles and of the PSD.
- Scale bar on the frame, and a button that saves the frame with its masks and labels as a PNG.
- Video and live view: a particle that has not moved since the previous frame is not counted again (switch in Settings).
- Two models: **Robust** (photometric augmentation, default; for cameras with changing light) and **Lab** (best on evenly lit frames).
- Scale calibration from beads of known size, confidence threshold, model input size, adaptive denoise.
- In-browser self-test that compares this device's results with the Python reference implementation.
- A warning while the scale is still the PolyS default, and a list of the tested limits.

The models only work on microscope images similar to the PolyS dataset; see the limitations in the main README.

## Run locally
```bash
npm install
npm run dev        # http://localhost:5173
npm run build      # production build in dist/ (copies the ONNX Runtime WASM files to public/ort first)
npm run preview    # serve the build on http://localhost:4173
```

## Deploy (Vercel)
Static site: framework preset **Vite**, build command `npm run build`, output directory `dist`. `vercel.json` sets the cross-origin isolation headers (`COOP: same-origin`, `COEP: require-corp`) that multi-threaded WebAssembly needs.

## Layout
| Path | Purpose |
| :--- | :--- |
| `src/lib/pipeline.ts` | Pre/post-processing: grayscale, adaptive denoise, letterbox, NMS, instance masks at full resolution, measurement. Port of the NumPy specification in `notebooks/11_onnx_browser_pipeline.ipynb`. |
| `src/worker/inference.worker.ts` | ONNX Runtime session (WebGPU → WASM fallback) and the per-frame pipeline, off the main thread. |
| `src/lib/useAnalyzer.ts` | React hook that owns the worker; model loading and frame analysis as promises. |
| `src/lib/stats.ts` | Size statistics, edge weights, histogram and CSV export. |
| `src/App.tsx` | The studio: sources, analysis loop, session statistics. |
| `src/components/` | Landing and page sections, viewer (masks, labels, hover), PSD chart, particle table, settings, self-test, shared UI and motion helpers. |
| `src/three/HeroScene.tsx` | The 3D scene on the landing page. |
| `public/config.json` | Model thresholds, µm/px scales, denoise settings (notebook 11) and the sample list (notebook 15). |
| `public/selftest/reference.json` | Expected particles per sample frame for the self-test (notebook 15). |
| `public/models/` | `robust.onnx`, `lab.onnx` (exported by notebook 11). |
| `public/samples/` | Sample frames from PolyS (OpenCrystalData, CC BY-SA 4.0). |

## Credits
- Dataset: PolyS, OpenCrystalData (CC BY-SA 4.0).
- Model architecture and training code: Ultralytics YOLOv8 (AGPL-3.0); weights fine-tuned for this project.
- Inference: ONNX Runtime Web (MIT). UI: React, Tailwind CSS, three.js with React Three Fiber, Motion, lucide icons, Fontsource fonts.
