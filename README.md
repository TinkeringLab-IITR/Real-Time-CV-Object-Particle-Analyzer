## Development Progress

### Week 2 - Particle instance segmentation

YOLOv8s-seg reached 91.95% instance F1 and a mean absolute count error of
2.20 particles per image on 99 held-out EMPS microscope images. On 73 validation
images, mean count error fell from 15.22 with automatic-polarity Watershed
to 2.14 with YOLO. Each detected mask produces a row of pixel measurements.

See the [Week 2 results and setup](docs/week2.md) for the training split,
mask matching, limitations, image inference and video-frame example.

### Week 1 — Classical Computer Vision Pipeline

Implemented an OpenCV-based image processing pipeline for detecting,
counting and measuring separated objects under non-uniform illumination.

#### Implemented Features

- Image loading and colour space conversion
- Gaussian and median filtering
- Global, Otsu and adaptive thresholding
- Morphological operations
- Background illumination correction
- Connected component analysis
- Contour extraction and area-based filtering
- Bounding box generation
- Object counting and centroid detection
- Geometric feature extraction
- Particle size distribution analysis

#### Processing Pipeline

Input Image → Grayscale Conversion → Noise Reduction →
Background Correction → Thresholding → Morphological Cleaning →
Contour Detection → Feature Extraction → Statistical Analysis

#### Experimental Results

The pipeline was evaluated on a sample image containing separated
rice grains under uneven illumination.

| Metric | Result |
|---|---:|
| Detected particles | 54 |
| D10 | 37.05 px |
| D50 | 41.65 px |
| D90 | 48.61 px |
| Distribution span | 0.278 |

The reported diameters are area-equivalent diameters calculated
from the detected particle contours.

Measurements are currently expressed in pixel units.
Physical calibration and quantitative accuracy evaluation are planned
for subsequent development stages.

#### Challenges and Observations

Direct Otsu thresholding incorrectly classified brighter background
regions as foreground due to non-uniform illumination.

Background estimation using an averaging filter followed by
background subtraction improved foreground separation and allowed
individual particle detection across the image.

#### Project Structure

- `notebooks/01_image_exploration.ipynb` — Image fundamentals
- `notebooks/02_opencv_processing.ipynb` — Image preprocessing
- `notebooks/03_particle_analysis.ipynb` — Particle detection and analysis
- `src/config.py` — Configuration and dataset path management
- `src/measurements.py` — Reusable geometric measurement functions
