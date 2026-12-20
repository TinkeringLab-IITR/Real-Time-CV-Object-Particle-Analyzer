# Particle Size Analyzer 🧪

Real-time computer-vision tool that turns microscope or optical images into a
**particle size distribution** in seconds, replacing 15–30 minutes of manual measurement
in labs working on crystallization, pharmaceuticals and materials science.

> Built for Tinkering Lab IITR Winter Projects 2026. 🚧 Work in progress, see [docs/ROADMAP.md](docs/ROADMAP.md).

## Working so far

- **Test images with known answers:** synthetic microscope images with exact particle sizes, plus blur,
  noise and uneven light
- **Particle mask:** finds particles in grey, colour or 16-bit images, dark or bright, also under uneven
  light. On synthetic images the total area is within about 1.5% of the truth
- **Measurements:** area, equivalent diameter, aspect ratio and circularity of every particle, leaving out
  the ones cut off by the edge of the image. On synthetic images, diameters are within 2% for particles of
  20 pixels and more

![Comparing three ways to find the particles](docs/images/preprocessing.png)

## What it will do

1. Segment every particle, including touching and overlapping ones (OpenCV watershed or YOLOv8-seg)
2. Convert pixels to microns using a calibration scale
3. Plot the size distribution live (histogram + cumulative curve, D10 / D50 / D90)
4. Export a CSV and a short report

## Tech stack

Python · OpenCV · Ultralytics YOLOv8 · NumPy / pandas · Plotly · Streamlit

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pytest -q
python -m scripts.compare_thresholds                # makes the picture and accuracy table
python -m scripts.compare_formulas                  # why area and shape are measured the way they are
```

In your own code:

```python
import cv2
from particle_analyzer.measurement import measure_particles
from particle_analyzer.preprocessing import make_mask
from particle_analyzer.segmentation import label_blobs

mask = make_mask(cv2.imread("my_image.png"))        # 255 = particle, 0 = background
for particle in measure_particles(label_blobs(mask)):
    print(particle.diameter, particle.aspect_ratio, particle.circularity)   # in pixels
```

## Project structure

```
particle_analyzer/
  synthetic.py       # draws test images with known particle sizes
  preprocessing.py   # image to black-and-white particle mask
  segmentation.py    # mask to separate, numbered particles
  measurement.py     # size and shape of every particle
scripts/
  compare_thresholds.py   # accuracy table and picture for the notes
  compare_formulas.py     # accuracy of different ways to measure size and shape
tests/               # pytest suite
docs/
  ROADMAP.md         # day-by-day build plan
  WALKTHROUGH.md     # design notes and code walkthrough
```
