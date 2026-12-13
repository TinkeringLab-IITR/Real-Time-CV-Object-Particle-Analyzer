Problem :
In industries and labs (like crystallization, pharmaceuticals, or materials science), measuring particle sizes manually takes 15–30 minutes

Solution:
Real-Time Computer Vision Object & Particle Size Analyzer will take optical/microscopic images or video streams, segments overlapping objects to measure their pixel/micron dimensions and will plot live size distribution curves on an interactive dashboard.

Proposed Approach:
1.	Firstly the image will be pre-processed with OpenCV. Applying grayscale conversion, thresholding, noise removal, and morphological operations. Use contour detection to identify basic particle boundaries. 
2.	Integrate a suitable pretrained YOLOv8-seg model using the Ultralytics library.(initially YOLOv8n-seg the nano model can be used.) open-source microscopy and particle datasets will be used to train the model further. Datasets like ”Kudo” can be used to start with or “particlesegmentation” dataset can be used for quick trials.
3.	Measure each mask: area, equivalent diameter and aspect ratio, converted to microns using a user-set calibration (µm per pixel).
4.	Organize particle measurements using NumPy and Pandas.
5.	Develop an interactive application using Streamlit.
    Allow users to upload images or provide video input.
    Segmented overlay: show each detected particle outlined and numbered on the original image, so missed or merged particles can be spotted by eye.
	  Size distribution: plot an interactive Plotly histogram of equivalent diameter with a cumulative percentage curve, updating as video frames are processed.
	  Summary: show the particle count, mean diameter, and D10, D50 and D90 (the diameters below which 10%, 50% and 90% of particles fall, by count).
	  Export: download a CSV with each particle's ID, area, equivalent diameter and aspect ratio.

Component	                                Technology
1. Programming Language	      -             Python
2. Image Processing	          -             OpenCV
3. Instance Segmentation	    -      YOLOv8-seg, Ultralytics
4. Alternative Segmentation	  -         OpenCV Watershed
5. Numerical Computation	    -              NumPy
6. Data Handling	            -              Pandas
7. Data Visualization	        -        Matplotlib / plotly
8. Dashboard	                -             Streamlit

opencv-python
- Reading and displaying images.
- Converting images to grayscale.
- Thresholding and noise removal.
- Morphological operations (erosion, dilation).
- Contour detection.
- Watershed segmentation.
- Extracting particle boundaries and geometric measurements.
- Reading video frames.

numpy-
- Manipulate image arrays.
- Calculate particle areas.
- Perform mathematical operations on segmentation masks.
- Calculate equivalent diameters.
- Store and process measurements.

ultralyticas
- Load pretrained YOLOv8-seg weights.
- Run segmentation on images.
- Extract individual particle masks.
- Obtain bounding boxes and confidence scores.
- Potentially fine-tune a model if required.

Pandas
- Create particle measurement tables.
- Organize diameter and area measurements.
- Calculate descriptive statistics.
- Export results into CSV files.

Scipy (for scientific computing functions if needed)
- Statistical analysis.
- Distribution fitting.
- Advanced numerical calculations.
- Signal and image-processing utilities, if needed.

matplotlib
- Plot particle-size histograms.
- Plot cumulative distribution curves.
- Visualize statistical results.
- Generate static scientific graphs.

plotly (for interactive graphs)
- Hover over a histogram to inspect values.
- Zoom into a particle-size distribution.
- Interactively explore graphs.

Streamlit
- Upload microscopy images.
- Accept video files.
- Allow calibration input.
- Display segmented images.
- Show particle measurement tables.
- Display distribution graphs.
- Download CSV reports.

Other python libraries may be used
1. Pillow(PIL) - Image loading and format handling
2. tqdm - Progress bars for processing many images
3. pytest - testing individual functions
