# Real-Time CV Object / Particle Size Analyzer

## Brief Plan & Proposed Approach
This project aims to build a real-time computer vision pipeline to detect, segment, and measure particle sizes from images and video streams.

### Planned Workflow
1. **Model Training & Segmentation:** Fine-tune a YOLOv8 instance segmentation model (`yolov8n-seg.pt`) on a custom particle dataset to accurately isolate individual particles.
2. **Size & Metric Extraction:** Compute pixel-level dimensions (area, diameter, bounding metrics) from segmentation masks and convert them to real-world units where calibration is available.
3. **Interactive UI:** Deploy a lightweight Streamlit web application (`app.py`) to run inference, visualize segmented outputs, and display particle size distributions.
4. **Iterative Improvements:** Add proper dependency management (`requirements.txt`), documentation, and performance/UI refinements across subsequent pull requests.