# 🔬 Real-Time Computer Vision Object & Particle Size Analyzer

An AI-powered computer vision application designed to automatically detect, segment, and measure particle sizes from microscopic images and video streams, while visualizing particle size distributions in real time.

## 📌 Problem Statement

In industries and research laboratories such as pharmaceuticals, crystallization, and materials science, particle size measurement is often performed manually. This process can be time-consuming (15–30 minutes), repetitive, and prone to human error, especially when dealing with overlapping particles.

This project aims to automate particle detection and size measurement using Computer Vision and Deep Learning techniques.

## 💡 Proposed Solution

We propose developing a **Real-Time Particle Size Analyzer** that uses image processing and instance segmentation to identify individual particles, including overlapping objects, and calculate their dimensions.

The system will:

1. Accept microscopic images or live video streams as input.
2. Detect and segment individual particles using a pretrained YOLOv8-seg model.
3. Use OpenCV to process segmented objects and extract their contours.
4. Calculate particle dimensions such as area, equivalent diameter, and bounding dimensions.
5. Convert pixel measurements into microns using a calibration factor.
6. Generate particle size distribution graphs and statistical summaries.
7. Display the results through an interactive Streamlit dashboard.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| OpenCV | Image processing, contour detection and measurement |
| YOLOv8-seg (Ultralytics) | Instance segmentation of individual particles |
| NumPy | Numerical computations and array operations |
| Pandas | Particle measurement data management |
| Matplotlib / Plotly | Particle size distribution visualization |
| Streamlit | Interactive analytics dashboard |

## ⚙️ Proposed System Workflow

```text
Microscopic Image / Video Input
              |
              ▼
      Image Preprocessing
         (OpenCV)
              |
              ▼
     YOLOv8 Instance Segmentation
              |
              ▼
       Particle Extraction
              |
              ▼
     Contour & Shape Analysis
              |
              ▼
       Size Measurement
     (Area / Diameter / Width)
              |
              ▼
       Pixel-to-Micron
          Calibration
              |
              ▼
     Statistical Analysis
              |
              ▼
    Particle Size Distribution
              |
              ▼
     Streamlit Dashboard
```

## 📊 Key Features

- **Automated Particle Detection:** Identify individual particles without manual inspection.
- **Instance Segmentation:** Separate individual particles, including overlapping objects.
- **Particle Size Measurement:** Calculate area, equivalent diameter, and other geometric properties.
- **Real-Time Analysis:** Process incoming video streams and display updated measurements.
- **Statistical Visualization:** Generate histograms and particle size distribution curves.
- **Interactive Dashboard:** Present processed images, measurements, and statistical insights in one interface.

## 📚 Prerequisites

- Basic Python programming knowledge.
- Familiarity with fundamental image processing concepts (helpful but not mandatory).
- Basic understanding of machine learning and computer vision.

No prior Chemical Engineering background is required.

## 🚀 Implementation Roadmap

**Phase 1: Understanding Computer Vision**
- Introduction to image processing.
- Understanding image segmentation and object detection.
- Exploring OpenCV fundamentals.

**Phase 2: Object Segmentation**
- Understanding YOLOv8 instance segmentation.
- Exploring pretrained segmentation models.
- Experimenting with open-source microscopic and particle datasets.

**Phase 3: Particle Measurement**
- Extracting particle contours.
- Calculating area and equivalent diameter.
- Implementing pixel-to-micron calibration.
- Handling overlapping particles.

**Phase 4: Visualization & Dashboard**
- Generating particle size distribution curves.
- Calculating statistical measurements.
- Building an interactive Streamlit dashboard.

**Phase 5: Integration & Testing**
- Integrating image and video input.
- Testing segmentation and measurement accuracy.
- Optimizing the complete pipeline for real-time analysis.

## 📂 Proposed Project Structure

```text
Particle-Size-Analyzer/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   └── yolov8_seg.pt
│
├── src/
│   ├── preprocessing.py
│   ├── segmentation.py
│   ├── measurement.py
│   └── visualization.py
│
├── app.py
├── requirements.txt
└── README.md
```

## 🔮 Future Scope

- Improve segmentation accuracy using domain-specific datasets.
- Support multiple particle shapes and sizes.
- Introduce automated particle classification.
- Enable batch processing of microscopic images.
- Explore applications in pharmaceutical manufacturing, material characterization, and crystallization research.

## 🎯 Expected Outcome

A functional computer vision application capable of detecting and measuring individual particles, generating particle size distribution statistics, and presenting the results through an interactive dashboard.

The project aims to demonstrate how AI and computer vision can reduce manual effort and improve the efficiency of particle characterization.
