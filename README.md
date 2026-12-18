Real-Time CV Object & Particle Analyzer

Overview

A real-time computer vision tool that detects objects and particles in a live camera feed or video file, measures them, and reports live statistics. The goal is a fast, readable pipeline that runs smoothly on a normal laptop without a GPU.

Proposed Approach

The system will be a modular pipeline, so each stage can be tested and improved on its own:

Capture: read frames from a webcam or video file using OpenCV, with a threaded reader to avoid dropped frames.
Segmentation: separate foreground from background using thresholding, morphological operations (opening and closing), and optionally background subtraction for static cameras.
Detection: find individual objects and particles with contour detection and connected-component analysis. Touching particles will be split with a distance transform and watershed.
Measurement: for each detected item, compute area, perimeter, equivalent diameter, centroid, aspect ratio, and circularity. Pixel measurements can be converted to real units with a simple calibration factor.
Visualization: overlay bounding boxes, contours, IDs, and live counts on the video feed.
Statistics and export: show a live size-distribution histogram and save per-frame and per-object results to CSV.
Tech Stack
Python 3
OpenCV
NumPy
Matplotlib (plots and histograms)
Pandas (CSV export)
Milestones
#	Milestone	Description
1	Project setup	Folder structure, requirements.txt, .gitignore
2	Capture and display	Live webcam or video feed with FPS counter
3	Preprocessing and segmentation	Threshold, morphology, tunable parameters
4	Detection	Contours, connected components, watershed splitting
5	Measurements	Size, shape metrics, and overlays on the frame
6	Analytics	Histograms, live statistics, CSV export
7	Optimization and polish	FPS tuning, usage docs, demo video or GIF

