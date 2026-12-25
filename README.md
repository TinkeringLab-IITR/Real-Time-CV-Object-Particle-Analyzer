# Real-Time CV Object & Particle Analyzer

## Overview
A real-time computer vision pipeline to detect, track, and analyze objects or particles from live webcam feeds or video files, extracting metrics such as count, size/area, centroid position, and velocity.

## Proposed Approach
1. **Input & Preprocessing**
   - Capture frames in real time using OpenCV (`cv2.VideoCapture`) from a webcam or recorded video.
   - Apply noise reduction (Gaussian/median blur), background subtraction or adaptive thresholding, and morphological operations to isolate foreground particles/objects.

2. **Detection & Segmentation**
   - Use contour detection and connected-components analysis for fast, lightweight particle/blob segmentation.
   - Optionally integrate a lightweight object detector (e.g., YOLOv8n) for complex or overlapping objects if needed.

3. **Tracking & Analysis**
   - Track detected centroids across consecutive frames (centroid/IoU tracking or Kalman filtering) to maintain consistent IDs.
   - Compute real-time statistics: total count, bounding area/diameter distribution, trajectories, and approximate speed.

4. **Visualization & Output**
   - Overlay bounding boxes, contour outlines, IDs, motion trails, and live FPS/count metrics directly onto the video stream.
   - Export summary metrics (CSV/plots) for post-run analysis.

## Planned Tech Stack
- **Language:** Python
- **Libraries:** OpenCV, NumPy, SciPy / Matplotlib (and Ultralytics YOLO if needed for object detection)

## Milestones
- [ ] Basic video capture and preprocessing pipeline
- [ ] Real-time detection and particle/object counting
- [ ] Multi-frame tracking and metric calculation (size, velocity)
- [ ] Live visualization dashboard and data export