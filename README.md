# Real-Time CV Object & Particle Size Analyzer

**Live app:** https://real-time-cv-object-particle-analyzer-nfsidvyar5ozmsgtjn3ajb.streamlit.app

Measuring particle sizes by hand from microscope images takes around 15 to 30 minutes a sample. The annoying part is that
particles touch each other, so simply counting blobs gets both the count and the sizes wrong. This tool finds each particle,
separates the touching ones, measures them and shows the size distribution.

![Dashboard](docs/dashboard.png)

## What it does

- Takes an image, a video or a camera snapshot
- Splits touching particles using a distance transform and watershed
- Measures area, equivalent diameter, perimeter, major and minor axis, aspect ratio and circularity
- Converts pixels to nm, µm or mm from a scale bar
- Shows D10, D50, D90, span, a histogram and cumulative curve (by number, area or volume)
- Exports the particle table and summary as CSV
- Has a real-time webcam mode (`live.py`), which runs locally

## Run it locally

```bash
git clone https://github.com/Arnav-1708/Real-Time-CV-Object-Particle-Analyzer.git
cd Real-Time-CV-Object-Particle-Analyzer
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
streamlit run app.py
```

`requirements.txt` uses the headless OpenCV because the web server has no screen. For `live.py` or the scripts in
`examples/`, which open windows, swap it for the normal one:

```bash
pip uninstall -y opencv-python-headless
pip install opencv-python
python live.py                                   # q to quit, s to save a frame
PYTHONPATH=. python examples/08_run_pipeline.py
```

## How it works

1. Grayscale and a small blur to reduce noise.
2. Otsu (or adaptive) threshold gives a black and white mask. The particle colour is picked automatically,
   assuming particles cover less of the picture than the background.
3. Opening removes specks, and holes inside particles are filled.
4. The distance transform gives every particle a peak at its centre. Pixels close to the peak of their own blob become seeds.
5. Watershed floods from the seeds, and where floods meet is the cut between two particles.
6. Each particle is measured, calibrated, and summarised into a size distribution.

Seeds are chosen per blob because one threshold for the whole image deletes small particles. On my two-size test image
that found only 9 of 39.

## Results

Tested on generated images where the true answer is known.

| Image | True count | Without splitting | With watershed | Median diameter error |
|---|---|---|---|---|
| Separated | 45 | 45 | 45 | -0.6% |
| Touching and overlapping | 40 | 32 | 40 | -1.0% |
| Light on dark | 45 | 45 | 45 | -0.8% |
| Noisy | 40 | 40 | 40 | -5.3% |
| Uneven lighting (adaptive) | 40 | 40 | 40 | 0.0% |
| Two sizes mixed | 39 | 39 | 39 | -1.4% |
| Elongated | 30 | 30 | 30 | not computed |
| Dense overlap | 70 | 57 | 66 | +0.3% |

Run the tests with `python -m pytest -q` (30 tests).

## Limitations

- Heavily overlapped or stacked objects have no visible neck, so they can't be separated.
- Shiny or patterned objects such as coins are hard. Reflections break the particle into pieces and shadows add false ones.
- Uneven lighting needs the adaptive threshold (plain Otsu found 26 of 40). Adaptive can add speckle on textured backgrounds.
- A group containing very different sizes can lose the small one if "Cluster splitting" is set high.
- Noise makes sizes read a little small.
- It only sees a 2D outline. Volume-based results assume roughly round particles.
- In video, the same particle is counted once in every sampled frame, so pooled results are not independent measurements.
- Most testing was on generated images. Real microscope images will need the settings tuned.

## Project layout

```
app.py               Streamlit dashboard
live.py              real-time webcam mode
particle_analyzer/   preprocessing, segmentation, measurement, distribution, plots, CSV
examples/            the small scripts I wrote while learning each step
samples/             test images, their generator and the true values
tests/               automated tests
```

## How I worked

I built this in stages, from thresholding up to the dashboard. I used AI assistants (Claude and Gemini)
to learn the concepts, write much of the code and debug it. I ran each stage, checked the output against
test images with known answers, and noted where it failed.

## License

GPL-3.0, see [LICENSE](LICENSE).