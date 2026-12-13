# Real-Time Computer Vision Object & Particle Size Analyzer

A tool that takes microscope or optical images (or video), separates individual
objects even when they overlap, measures their sizes, and shows live size
distribution curves on an interactive dashboard.

## Proposed Approach

This approach is a starting plan and is open to change as we test what works.

1. **Preprocessing:** the use of openCV fir grayscaling, noise reudction and other processes (which i will learn in the coming weeks) to get the images ready for segementation
2. **Segmentation:** in the sample image, particles may be touching or overlapping, messing with the measurements, thus a segmentation model will be implemented for outlining the exact shape of the particles.

(the mentioned YOLOv8-seg model is trained for everyday objects and may not perform well for microscope slides, in which other methods such as openCV watershed may be used)

3. **Measurement:** for each particle the following (in the future, possibly other) measurements will be taken:
-area
-diameter
-length to width ratio

4. **Making the dashboard:** creating an interactive dashboard for the user to upload image and get various statistics and plots with the help of Streamlit and matplotlib.
