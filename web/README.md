# ParticleScope — web app

Real-time particle segmentation and size analysis that runs entirely in the browser. A YOLOv8n-seg model fine-tuned on the PolyS dataset is executed with ONNX Runtime Web (WebGPU when available, multi-threaded WebAssembly otherwise). Frames never leave the user's device.

## Features
- Sources: demo stream of PolyS frames, image files (multi-select or drag and drop), video files, live camera.
- Per particle: area, equal-area diameter, aspect ratio, confidence; edge-cut particles are shown but not measured.
- Live number-based particle size distribution with D10 / D50 / D90, mean, SD, CV and span, for the current frame or the whole session.
- CSV export of all measured particles and of the PSD.
- Two models: **Robust** (photometric augmentation, default; for cameras with changing light) and **Lab** (best on evenly lit frames).
- Scale calibration from beads of known size, confidence threshold, model input size, adaptive denoise.
- In-browser self-test that compares this device's results with the Python reference implementation.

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
| `src/components/` | Viewer (masks, labels, hover), PSD chart, statistics, particle table, settings, self-test. |
| `public/config.json` | Model thresholds, µm/px scales, denoise settings and sample list, written by notebook 11. |
| `public/models/` | `robust.onnx`, `lab.onnx` (exported by notebook 11). |
| `public/samples/` | Sample frames from PolyS (OpenCrystalData, CC BY-SA 4.0). |

## Credits
- Dataset: PolyS, OpenCrystalData (CC BY-SA 4.0).
- Model architecture and training code: Ultralytics YOLOv8 (AGPL-3.0); weights fine-tuned for this project.
- Inference: ONNX Runtime Web (MIT). UI: React, Tailwind CSS, lucide icons.
