# Particle Size Analyzer 🧪

Real-time computer-vision tool that turns microscope or optical images into a
**particle size distribution** in seconds, replacing 15–30 minutes of manual measurement
in labs working on crystallization, pharmaceuticals and materials science.

**Live app:** https://particle-size-analyzer.streamlit.app

> Built for Tinkering Lab IITR Winter Projects 2026. 🚧 Work in progress, see [docs/ROADMAP.md](docs/ROADMAP.md).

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
- **App:** upload a photo, choose the method, and check every outline by eye. Particles that are left out (cut off
  by the edge, or too small) are shown and counted. Give it the scale, and it shows D10 / D50 / D90 with their
  uncertainty, a histogram and the cumulative curve in µm, by number or by volume
- **Downloads:** every particle as a CSV table, and a one-page PDF report with the outlined photo, the charts, the
  D values with their uncertainty, and the settings that were used
- **Video and live camera:** looks at a frame now and then, and the distribution grows while you watch. Frames that
  still show the same particles are skipped, so that a sample standing still isn't counted again and again. Tested
  with a drawn video, not yet with a real microscope
- **Two ways to find particles:** the classical one above, and a neural network (YOLOv8-seg) trained further
  on those SEM photos. Both give the same kind of result, so everything after them stays the same

- **Large photos:** up to 40 megapixels. A photo of 20 megapixels takes about 2 seconds instead of 10, with the same D50
  to within 1%

![The app](docs/images/app.png)

![Measuring a video](docs/images/video.png)

<img src="docs/images/report.png" alt="The PDF report" width="420">

### Which one is better?

On 25 real SEM photos that neither method had seen, against outlines drawn by hand (1283 particles of at least
15 pixels, values for a typical particle or photo):

| Method | Found | Correct | Size error | Count error | D50 error |
|---|---|---|---|---|---|
| Classical, settings tuned on the training photos | 51.9% | 56.5% | 5.0% | 36.6% | 34.1% |
| YOLOv8-seg | 94.1% | 87.5% | 2.6% | 7.4% | 2.8% |

On synthetic images with dark particles, which the network never saw in training, it is the other way round:
the classical way finds nearly all of them and YOLO only about half to two thirds. For such photos, tick "The particles
are darker than the background", and YOLO looks at the negative instead. Many validation photos show
the same powders as the training photos, so expect less from YOLO on a new powder. Details:
[Day 9 and Day 10 in the walkthrough](docs/WALKTHROUGH.md).

![The two methods on three validation photos](docs/images/backends.png)

### Limits

Tested on ten kinds of difficult photo (seven drawn, three real; table in Day 14 of [the walkthrough](docs/WALKTHROUGH.md)):

- **Classical** copes with noise, weak contrast and uneven light, but cuts rough, shaded grains to pieces: on one real
  photo of copper powder it found only 13%.
- **YOLO** is good at such grains (80 to 100% found), but fails on photos that are very noisy, blurred or pale.
- **Out of focus** means sizes that are too large (9% in the test), and the app can't tell.
- **Particles under 10 pixels** are measured badly, and heavy overlaps hide 1 in 6 particles. For small ones the app
  shows a warning.

![Ten difficult photos](docs/images/stress.jpg)

### Splitting touching particles

![Particles before and after splitting](docs/images/splitting.png)

![Comparing three ways to find the particles](docs/images/preprocessing.png)

## Tech stack

Python · OpenCV · scikit-image · Ultralytics YOLOv8 (training) · ONNX Runtime · NumPy / pandas · Plotly · matplotlib · Streamlit

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
streamlit run app.py                                # the app, opens in the browser
pytest -q
python -m scripts.compare_thresholds                # makes the picture and accuracy table
python -m scripts.compare_formulas                  # why area and shape are measured the way they are
python -m scripts.compare_splitting                 # how well touching particles are separated
python -m scripts.size_distribution                 # image to D10 / D50 / D90 in µm, against the truth
python -m scripts.make_synthetic_dataset data/raw/synthetic   # a dataset in the Roboflow format
python -m scripts.dataset_summary data/raw/synthetic          # what is in a dataset
python -m scripts.convert_coco data/powder-sem/train/_annotations.coco.json data/raw/powder-sem --valid 0.2
python -m scripts.dataset_summary data/raw/powder-sem         # the real SEM powder photos
python -m scripts.stress_test data/raw/powder-sem             # ten kinds of difficult photo
python -m scripts.measure_speed                               # time for small and large photos
```

The trained network is in `models/`, and running it needs nothing extra. Only training it again needs PyTorch (over
1 GB):

```bash
pip install -r requirements-yolo.txt
python -m scripts.train_yolo data/raw/powder-sem              # optional: train it again, about an hour
python -m scripts.compare_backends data/raw/powder-sem        # the comparison above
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
app.py               # the Streamlit app: choose photo, video or camera
ui/                  # its pages, the panel on the left, and the results
particle_analyzer/
  images.py          # opens an uploaded photo
  analysis.py        # which particles count, and their measurements
  overlay.py         # outlines drawn over the photo
  synthetic.py       # draws test images with known particle sizes
  preprocessing.py   # image to black-and-white particle mask
  segmentation.py    # mask to separate, numbered particles (watershed)
  measurement.py     # size and shape of every particle
  calibration.py     # pixels to µm, with the uncertainty of the scale
  charts.py          # histogram and cumulative curve
  export.py          # the table with every particle, and the CSV file
  report.py          # the one-page PDF
  distribution.py    # D10 / D50 / D90, span, histogram, and their uncertainty
  backends.py        # one interface for both ways to find particles
  yolo.py            # the neural network behind that interface
  video.py           # frames from a video or camera, without counting particles twice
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
  train_yolo.py           # trains YOLOv8-seg on the SEM photos
  tune_classical.py       # best classical settings for the SEM photos
  make_sample_video.py    # the example video, and its result against the truth
  compare_views.py        # how to recognise that two frames show the same particles
  stress_test.py          # ten kinds of difficult photo
  measure_speed.py        # time for small and large photos
  compare_backends.py     # classical against YOLO on real photos
data/
  powder-sem/        # the real dataset, as exported (CC BY 4.0, see ATTRIBUTION.md)
samples/             # example photo and video for the app
models/              # the trained network: .onnx is used by the app, .pt is what training saved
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

## Software credit

The network is [Ultralytics YOLOv8n-seg](https://github.com/ultralytics/ultralytics) (AGPL-3.0), trained further
on the dataset above. The weights in `models/` are derived from theirs, so AGPL-3.0 applies to them too.

## AI use

I chose this project, set its schedule and directed the work. Claude, Anthropic's AI assistant, contributed
most of the code under my direction.
