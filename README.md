Real-Time Computer Vision Object & Particle Size Analyzer
- Aditya Ranjan (25117012)
About the Project

Measuring particle sizes is an important part of many industrial and laboratory processes. These include crystallization, pharmaceutical manufacturing and materials science. However, doing this manually can take a lot of time, especially when dealing with large numbers of particles or images where particles overlap.

The goal of this project is to create a computer vision tool that can analyse microscopic and optical images. It will identify individual particles, including those that are touching or overlapping, measure their dimensions and generate particle-size distribution graphs.

I also want to extend the system to work with videos and live streams so that users can analyse particles and view the results through an interactive dashboard.

What I Plan to Build

The application will include the following features:

Image and Video Input: Users can upload microscopic or optical images and explore video stream processing.

Particle Detection: The system will identify and count individual particles in an image.

Instance Segmentation: It will separate individual particles, including those that are touching or overlapping.

Size Measurement: It will calculate properties such as area, equivalent diameter and aspect ratio for each particle.

Image Calibration: It will convert pixel measurements into real-world units such as microns using a known scale in the image.

Particle Size Distribution: It will generate histograms and cumulative curves to show the distribution of particle sizes.

Interactive Dashboard: Users will be able to view segmented images, measurements and statistical results in one place.

Data Export: Users will be able to download particle measurements and analysis results as CSV files.

Proposed Technical Approach

I will start with basic image-processing methods and gradually explore more advanced segmentation techniques.

1. Image Processing with OpenCV

I will work on grayscale conversion and image preprocessing to improve image quality. I will also explore thresholding and morphological operations to identify particles. Contour detection will be used to find particle boundaries and extract basic properties.

2. Particle Segmentation

Separating particles that are touching or overlapping is one of the main challenges of this project.

I plan to explore two approaches:

OpenCV-based segmentation using techniques such as watershed.

YOLOv8 instance segmentation using the Ultralytics library.

I want to test both approaches and understand which works better for different types of particle images.

3. Particle Size Analysis

Once individual particles have been segmented I will calculate their area and perimeter along with equivalent circular diameter and aspect ratio.

I will also explore converting pixel measurements into microns using image calibration.

These measurements will be used to generate particle-size distribution graphs and other statistical summaries.

4. Interactive Dashboard

I plan to build a user interface using Streamlit where users can upload images or videos and view the analysis results.

The dashboard will display the original and segmented images along with individual particle measurements. It will also show the total particle count and summary statistics.

Users will be able to explore particle-size distribution histograms and cumulative curves and download the results as CSV files.

Tools and Technologies

Programming: Python

Image Processing: OpenCV

Instance Segmentation: YOLOv8-seg (Ultralytics)

Numerical Computation: NumPy

Data Analysis: Pandas

Visualization: Matplotlib and Plotly

Dashboard: Streamlit

Development Approach

I will build the application gradually. I will first focus on getting the basic image-processing and particle-detection pipeline working. Once that is in place I will work on improving segmentation for overlapping particles and implementing particle-size measurements.

After that I will add image calibration and integrate the different components into an interactive dashboard.

Video processing performance improvements and deployment will be explored as the application develops.

I also plan to test the system on different sample images including images with noise irregularly shaped particles and overlapping objects. This will help me understand how well the system performs and where it might struggle.

Expected Deliverables

A modular Python pipeline for detecting segmenting and measuring particles.

An interactive Streamlit dashboard for visualizing particle-analysis results.

Particle-size distribution graphs and CSV export functionality.

A GitHub repository containing the implementation and documentation.

A short demonstration video showing the application in action.

Current Status

The project is currently in the planning and initial development stage. I will begin with image preprocessing and basic particle detection.

License

This project is licensed under the GNU General Public License v3.0 (GPL-3.0) as specified in the repository.
