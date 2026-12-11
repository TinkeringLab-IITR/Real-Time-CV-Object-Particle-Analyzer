# Real-Time CV Object & Particle Analyzer

## Proposed Methodology

The project will be developed in stages, starting with image analysis and then extending it to video. The first version will focus on getting reliable particle measurements before optimizing for real-time performance.

1. **Image input and calibration**  
   Load optical or microscopic images (video input can be added next). Use a scale bar or calibration image to find the pixel-to-micron ratio. Without calibration, report measurements in pixels.

2. **Preprocessing and basic segmentation**  
   Use OpenCV to reduce noise, improve contrast and separate particles from the background. Extract contours to measure particles that are clearly separated. For touching particles, try distance-transform and watershed segmentation as a simple baseline.

3. **Instance segmentation with YOLOv8-seg**  
   Test a pretrained YOLOv8-seg model on a suitable open particle or microscopy dataset. Since general-purpose weights may not recognize particles, fine-tune the model on a small labelled subset only if needed. Compare its masks with the OpenCV baseline, especially for overlapping particles.

4. **Particle measurement**  
   Calculate each particle's area and bounding dimensions from its contour or segmentation mask. Use area to estimate an equivalent circular diameter. Convert pixel measurements to microns wherever calibration is available, and filter out tiny noise regions.

5. **Size distribution and dashboard**  
   Display the input image with segmentation overlays, detected particle count and a table of measurements. Use Matplotlib or Plotly to show a size-distribution histogram and cumulative distribution, along with basic statistics such as mean, median and D10/D50/D90.

6. **Testing and video support**  
   Check the measurements against a small set of manually labelled images and record segmentation quality and processing speed. Once image analysis works reliably, process video frames and add a live camera option if performance allows.

## Tools

- **Python and OpenCV** – image preprocessing, contours and baseline segmentation
- **Ultralytics YOLOv8-seg** – instance segmentation
- **NumPy and Pandas** – measurement handling
- **Matplotlib / Plotly** – size distribution plots
- **Streamlit** – interactive dashboard

The initial goal is a working image-based analyzer with calibrated measurements and clear size-distribution plots. Video and live camera analysis will be added after that pipeline is stable.
