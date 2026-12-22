# Particle Size Analyzer 🧪

Real-time computer-vision tool that turns microscope or optical images into a
**particle size distribution** in seconds, replacing 15–30 minutes of manual measurement
in labs working on crystallization, pharmaceuticals and materials science.

> Built for Tinkering Lab IITR Winter Projects 2026. 🚧 Work in progress, see [docs/ROADMAP.md](docs/ROADMAP.md).

## AI use

Most of the code, tests and documentation in this project was written by Claude (Anthropic's AI
assistant) at my direction. I chose the project and am responsible for it.

## Working so far

- **Test images with known answers:** synthetic microscope images with exact particle sizes, plus blur,
  noise and uneven light
- **Particle mask:** finds particles in grey, colour or 16-bit images, dark or bright, also under uneven
  light. On synthetic images the total area is within about 1.5% of the truth
- **Measurements:** area, equivalent diameter, aspect ratio and circularity of every particle, leaving out
  the ones cut off by the edge of the image. On synthetic images, diameters are within 2% for particles of
  20 pixels and more

- **Touching particles:** a watershed separates particles that touch or overlap a little. With overlaps of up
  to 6 pixels between 30-pixel particles it finds 97 to 100% of them, depending on their shape and size
- **Microns and size distribution:** pixels to µm from a scale bar, then D10 / D50 / D90, span, mean and a
  histogram, by number or by volume, each D value with its uncertainty (from the scale and from how many
  particles were measured). On 600 synthetic particles every D value is within 1% of the truth
- **Hand-labelled datasets:** reads photos with particle outlines in the YOLOv8 segmentation format, and
  converts "COCO Segmentation" exports into it, so any method can be scored against a person's
  outlines. The project uses 127 SEM photos of metal powders with 7086 hand-drawn outlines (see the
  credit below). How to pick a dataset and what its licence asks for: [docs/DATASET.md](docs/DATASET.md)

![Particles before and after splitting](docs/images/splitting.png)

![Comparing three ways to find the particles](docs/images/preprocessing.png)

## What it will do

1. A second way to find particles, with a neural network (YOLOv8-seg), compared with this one
2. Plot the size distribution live in an app (histogram + cumulative curve)
3. Export a CSV and a short report

## Tech stack

Python · OpenCV · scikit-image · Ultralytics YOLOv8 · NumPy / pandas · Plotly · Streamlit

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pytest -q
python -m scripts.compare_thresholds                # makes the picture and accuracy table
python -m scripts.compare_formulas                  # why area and shape are measured the way they are
python -m scripts.compare_splitting                 # how well touching particles are separated
python -m scripts.size_distribution                 # image to D10 / D50 / D90 in µm, against the truth
python -m scripts.make_synthetic_dataset data/raw/synthetic   # a dataset in the Roboflow format
python -m scripts.dataset_summary data/raw/synthetic          # what is in a dataset
python -m scripts.convert_coco data/powder-sem/train/_annotations.coco.json data/raw/powder-sem --valid 0.2
python -m scripts.dataset_summary data/raw/powder-sem         # the real SEM powder photos
```

In your own code:

```python
import cv2
from particle_analyzer.calibration import Calibration
from particle_analyzer.distribution import summarize
from particle_analyzer.measurement import measure_particles
from particle_analyzer.preprocessing import make_mask
from particle_analyzer.segmentation import split_touching

mask = make_mask(cv2.imread("my_image.png"))        # 255 = particle, 0 = background
particles = measure_particles(split_touching(mask))
for particle in particles:
    print(particle.diameter, particle.aspect_ratio, particle.circularity)   # in pixels

calibration = Calibration.from_scale_bar(bar_pixels=200, bar_microns=100)   # 0.5 µm per pixel
summary = summarize(calibration.length([p.diameter for p in particles]), "volume")
print(summary.d10, summary.d50, summary.d90, summary.span)                  # in µm
```

## Project structure

```
particle_analyzer/
  synthetic.py       # draws test images with known particle sizes
  preprocessing.py   # image to black-and-white particle mask
  segmentation.py    # mask to separate, numbered particles (watershed)
  measurement.py     # size and shape of every particle
  calibration.py     # pixels to µm, with the uncertainty of the scale
  distribution.py    # D10 / D50 / D90, span, histogram, and their uncertainty
  evaluation.py      # compares found particles with the true ones
  dataset.py         # reads and writes hand-labelled datasets (YOLOv8 segmentation format)
  coco.py            # converts "COCO Segmentation" exports into that format
scripts/
  compare_thresholds.py   # accuracy table and picture for the notes
  compare_formulas.py     # accuracy of different ways to measure size and shape
  compare_splitting.py    # accuracy of different ways to separate touching particles
  size_distribution.py    # the whole pipeline in µm, against the truth
  make_synthetic_dataset.py  # synthetic photos as a dataset
  dataset_summary.py      # photos, particles and sizes in a dataset
  convert_coco.py         # a COCO Segmentation export into the YOLO layout
data/
  powder-sem/        # the real dataset, as exported (CC BY 4.0, see ATTRIBUTION.md)
tests/               # pytest suite
docs/
  ROADMAP.md         # day-by-day build plan
  DATASET.md         # choosing and downloading a dataset, and its licence
  WALKTHROUGH.md     # design notes and code walkthrough
```

## Dataset credit

*particleSegmentation* by *particleResearch*, from Roboflow Universe
(https://universe.roboflow.com/particleresearch/particlesegmentation-ifufn), licensed under
CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Outlines converted to label images; no other
changes.
