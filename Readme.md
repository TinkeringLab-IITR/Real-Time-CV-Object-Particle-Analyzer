# Real-Time Object & Particle Size Analyzer

Measure particle sizes from microscope images and video in place of slow manual measurement.

**Status:** foundation in progress. The app can upload an image, display it, and run a first OpenCV watershed segmentation.

## Run locally
```bash
python -m pip install -r requirements.txt
streamlit run app.py
```
Upload a microscope image and choose **Run segmentation** to see the watershed boundary overlay.

## What it will do
- Accept an image or video upload
- Segment individual particles, including touching and overlapping ones
- Report count, area, equivalent diameter and aspect ratio in pixels and microns
- Show an overlay, a size histogram and a cumulative curve
- Export a CSV report

## Approach
1. **Baseline:** OpenCV thresholding + watershed. No training needed.
2. **Model:** YOLOv8-seg fine-tuned on a particle dataset. The stock weights are trained on everyday objects (COCO), not particles.
3. **Compare** both against hand measurements.
4. **App:** Streamlit dashboard, deployed on Streamlit Community Cloud.

## Path
- [ ] Phase 0: Setup
- [ ] Phase 1: OpenCV baseline
- [ ] Phase 2: Measurements and size table (**Milestone 1**)
- [ ] Phase 3: Dataset and YOLOv8-seg training
- [ ] Phase 4: Streamlit dashboard for images (**Milestone 2**)
- [ ] Phase 5: Video support
- [ ] Phase 6: Testing and limitations
- [ ] Phase 7: Deployment and demo video

Details and tutorials are in [ROADMAP.md](ROADMAP.md).

## Current structure
```
├── app.py                  # Streamlit upload and display interface
├── analyzer/
│   └── watershed.py        # preprocessing and watershed segmentation
├── particle.jpg            # sample image
└── requirements.txt        # runtime dependencies
```

Measurement, model inference, charts, video support, and automated tests are still planned.

## Tech stack
Python, OpenCV, NumPy, pandas, Ultralytics YOLOv8, Plotly, Streamlit

## License
This repository is licensed under GPL-3.0 (see [LICENSE](LICENSE)). Ultralytics YOLOv8 is a dependency with its own AGPL-3.0 license. Datasets keep their own licenses and are credited here once chosen.
