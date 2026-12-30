# Particle Size Analyzer 🧪

**A photo from a microscope goes in, a particle size distribution comes out**: D10, D50 and D90 in microns, each with
its uncertainty, a chart, a CSV table and a one-page PDF.

**Live app:** https://particle-size-analyzer.streamlit.app (it sleeps when nobody uses it, so the first visit can take
a minute)

> Built for Tinkering Lab IITR Winter Projects 2026. This page is written as a report to a lab that wants to use the
> tool: the problem, the method, how well it works, and where it doesn't. Build plan: [docs/ROADMAP.md](docs/ROADMAP.md).

## Summary

| Question | Answer |
|---|---|
| Does it measure right? | On drawn images with known sizes, every D value was within 1% of the truth (600 particles). |
| And on real photos? | On 25 SEM photos of metal powder, compared with outlines drawn by hand, D50 was off by 2.8% in a typical photo, and within 10% in 21 of 25. That is the neural network. The classical method isn't suited to such photos. |
| How long does it take? | About 2 seconds or less per photo on an ordinary computer, up to 20 megapixels. |
| When should I not trust it? | Blurred photos, particles under 10 pixels, heavy overlap, or a kind of photo it wasn't tested on. See [Limitations](#limitations). |
| Has a lab used it? | Not yet. All tests used drawn images and a public dataset. |

![The app](docs/images/app.png)

## The problem

The size of its particles decides how fast a tablet dissolves, how a powder flows and how a crystal product filters.
Labs without a laser diffraction instrument measure by hand: open a microscope photo, draw a line across each particle,
type the numbers into a table. This project started from an estimate of 15 to 30 minutes per sample. (That number is
from the project proposal. It was not timed here.)

Time is not the only problem. The slower the work, the fewer particles get measured, and the less certain the result. A
list of sizes typed into a table doesn't say how uncertain it is.

## What you get

- **Every outline is drawn on the photo**, so you can check the result by eye. Particles cut off by the edge, or too small,
  are left out, shown in orange and counted.
- **D10, D50, D90, mean and span, each D value with a ±**, by number or by volume, with a histogram and the
  cumulative curve.
- **Downloads:** a CSV table with every particle, and a PDF page with the photo, the charts, the numbers and all settings.
- **Photos** up to 40 megapixels, grey or colour, also 16 bit. **Videos and a live camera:** the distribution grows while
  you watch, and views that were already counted are skipped. One run looks at no more than 500 frames.

<img src="docs/images/report.png" alt="The PDF report" width="420">

## The method

```
photo ──▶ find the particles ──▶ measure each one ──▶ pixels to µm ──▶ distribution ± uncertainty
          classical or YOLO       area, diameter,       scale bar        D10 / D50 / D90
                                  shape
```

1. **Find the particles**, in one of two ways. You choose, and everything after it is the same.
   - **Classical:** remove noise and uneven light, separate dark from bright, then split touching particles with a
     watershed. Needs no training.
   - **YOLOv8-seg:** a neural network, trained further on 102 SEM photos of metal powder.
2. **Measure each particle.** Its size is the diameter of a circle with the same area, `d = 2·√(A/π)`, the usual choice for
   particles that aren't round. Particles cut off by the edge are left out, because their full size is unknown.
3. **Convert to microns** with a scale bar or a known µm per pixel. Each end of a bar is read to about one pixel, so a
   200 pixel bar gives a scale that is uncertain by 0.7%.
4. **Describe the distribution.** Number-weighted (every particle counts once) or volume-weighted (every particle counts by d³, as in laser
   diffraction). The ± combines the scale with how many particles were measured (bootstrap).

![Particles before and after splitting](docs/images/splitting.png)

### Which method for which photo?

| Your photo | Choose |
|---|---|
| Evenly dark or bright particles on a plain background, also with noise or weak contrast | Classical |
| Rough or shaded grains, as in SEM photos of powder | YOLOv8-seg |
| Dark particles and YOLO | Tick "The particles are darker than the background" |
| Something else | Try both and look at the outlines |

## Validation

Every table comes from a script in this repository, so you can run it again. Details and more tables:
[docs/WALKTHROUGH.md](docs/WALKTHROUGH.md).

### 1. Known sizes: drawn images

Ten drawn images with noise, blur and touching particles, 600 particles in total, classical method
(`scripts/size_distribution.py`):

| | True | Measured | Error |
|---|---|---|---|
| D10 / D50 / D90 by number | 9.59 / 14.74 / 23.18 µm | 9.51 / 14.70 / 23.18 µm | -0.9% / -0.2% / 0.0% |
| D10 / D50 / D90 by volume | 13.64 / 21.08 / 33.50 µm | 13.61 / 21.11 / 33.54 µm | -0.2% / +0.1% / +0.1% |

This shows that the measuring and the statistics are right. It does not show that real particles are found.

### 2. Real photos: outlines drawn by hand

25 SEM photos of metal powder that neither method had seen, 1283 particles of at least 15 pixels
(`scripts/compare_backends.py`):

| Method | Found | Correct | Size error of a particle | Count error |
|---|---|---|---|---|
| Classical, settings tuned on the training photos | 51.9% | 56.5% | 5.0% | 36.6% |
| YOLOv8-seg | 94.1% | 87.5% | 2.6% | 7.4% |

*Found*: share of the real particles that were found. *Correct*: share of the found ones that are real. Errors are for a
typical particle or photo (the median).

What matters in the end are the D values (`scripts/validate_sizes.py`). Typical error, and in how many of the 25 photos it
was at most 10%:

| | D10 | D50 | D90 |
|---|---|---|---|
| Classical, by number | 55.2% (4) | 34.1% (6) | 20.6% (6) |
| Classical, by volume | 20.7% (5) | 15.7% (7) | 14.9% (8) |
| YOLOv8-seg, by number | 9.2% (14) | 2.8% (21) | 1.6% (23) |
| YOLOv8-seg, by volume | 2.3% (22) | 3.0% (23) | 1.2% (25) |

![D50 by hand and measured, one dot per photo](docs/images/validation.png)

*One dot per photo. On the line, the tool and the person agree. The grey band is ±10%.*

- **D10 by number is the weak point of YOLO**: only the smallest particles decide it, so a few
  that are missed or invented move it a lot.
- **The one YOLO dot far off the line** (-48%) is a photo with only 4 whole particles. A photo like that has no meaningful D50.

![The two methods on three validation photos](docs/images/backends.png)

### 3. Is the ± honest?

An honest ± (one standard deviation) contains the truth about 68% of the time. 400 samples were drawn by computer
from a powder with known D values:

| Particles measured | D10, D50, D90 by number | D10, D50 by volume | **D90 by volume** |
|---|---|---|---|
| 30 | 65%, 67%, 65% | 64%, 61% | **31%** |
| 100 | 63%, 66%, 68% | 67%, 69% | **46%** |
| 400 | 71%, 65%, 66% | 70%, 64% | **59%** |

So the ± is about right, except for the volume D90. That value is decided by a few of the largest particles, and with few
particles they are often not in the photo at all. The app and the PDF say so below 1,000 particles.

### 4. Difficult photos

Ten kinds of difficulty, one at a time (`scripts/stress_test.py`; full table in Day 14 of
[the walkthrough](docs/WALKTHROUGH.md)):

![Ten difficult photos](docs/images/stress.jpg)

## Limitations

**In the photo**

- **Out of focus** means sizes that are too large (9% in the test). The app can't tell, so check the sharpness yourself.
- **Photos through an eyepiece** (a round view with black around it) need *Dark particles* or *Bright particles* chosen by
  hand. This was only tested with drawn photos. Cropping to a rectangle inside the view is safer.
- **Particles under 10 pixels** are measured badly. The app shows a warning.
- **Heavy overlap** hides about 1 in 6 particles from the classical method, and more from YOLO.
- **Classical** cuts rough, shaded grains to pieces: on one real photo of copper powder it found only 13%.
- **YOLO** fails on photos that are very noisy, blurred or pale, and on dark particles without the tick.

**In the evidence**

- **One kind of real photo:** SEM photos of metal powders. Crystals, tablets, sand or photos from a light microscope were not
  tested.
- **Similar powders in training and test.** Many test photos show the same powders as the training photos. Expect less from
  YOLO on a new powder.
- **The hand-drawn outlines aren't perfect** either. Some small particles in the background were not outlined.
- **The real photos were compared in pixels**, because the dataset has no scale. Microns were only tested on drawn images.
- **Never compared with another instrument**, such as laser diffraction. **Video** was only tested with a drawn one.

**In the method**

- **Volume is a guess from a flat picture**: a ball with the same outline area. For needles or flakes that is wrong.
- **The ± covers the number of particles and the scale**, not particles that were missed or outlined wrongly.
- **The particles in the photo must be a fair sample of the powder.** No statistics can check that.

## How to get a good result

1. Take a sharp photo in which most particles are at least 20 pixels wide.
2. Use the longest scale bar you can, and take several photos of the same sample. With 100 particles, D50 by number is
   uncertain by about 4%, with 400 by about 2%.
3. **Look at the outlines before you use the numbers.**
4. For a new kind of sample, outline one photo by hand and compare before you rely on the tool.

## Tech stack

Python · OpenCV · scikit-image · Ultralytics YOLOv8 (training) · ONNX Runtime · NumPy / pandas · Plotly · matplotlib · Streamlit

## Run it yourself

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
python -m scripts.validate_sizes data/raw/powder-sem          # D values and ± in the tables above
```

The trained network is in `models/`, and running it needs nothing extra. Only training it again needs PyTorch (over
1 GB):

```bash
pip install -r requirements-yolo.txt
python -m scripts.train_yolo data/raw/powder-sem              # optional: train it again, about an hour
python -m scripts.compare_backends data/raw/powder-sem        # found / correct, and the picture above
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
  validate_sizes.py       # are the D values and their ± right?
data/
  powder-sem/        # the real dataset, as exported (CC BY 4.0, see ATTRIBUTION.md)
samples/             # example photo and video for the app
models/              # the trained network: .onnx is used by the app, .pt is what training saved
tests/               # pytest suite
docs/
  ROADMAP.md         # day-by-day build plan
  DATASET.md         # choosing and downloading a dataset, and its licence
  WALKTHROUGH.md     # design notes and code walkthrough
  DEMO_SCRIPT.md     # a demo of two minutes, step by step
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

I chose this project, set its schedule and deadline, set up the accounts for the live app and directed the work. Under my
direction, Claude, Anthropic's AI assistant, contributed most of the code.
