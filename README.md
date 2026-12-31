# Particle Size Analyzer (psa)

> Measure the size of particles, grains, cells or droplets in microscope and camera images, from a photo or a live webcam, with plain Python and OpenCV.

![status](https://img.shields.io/badge/stage-5%20of%2013-blue) ![license](https://img.shields.io/badge/license-MIT-green)

## Use cases

- **Materials lab:** grain or powder size distribution from an optical microscope image.
- **Biology:** counting and sizing cells or nuclei in fluorescence images.
- **Food and pharma QC:** checking droplet, bubble or pill size against a spec.
- **Classroom / tinkering:** live webcam measurement of coins, beads or seeds with a reference object for scale.

## Planned features

- [x] Load colour, grayscale and 16-bit images safely (`psa.io`)
- [x] Synthetic particle images with known ground truth (`psa.synthetic`)
- [x] Pre-processing: denoise, background correction, contrast (CLAHE) in one configurable chain (`psa.preprocess`)
- [x] Thresholding into a binary mask: Otsu, triangle, adaptive, manual, one `invert` flag for dark particles (`psa.segment`)
- [x] Mask clean-up: opening/closing with a disc, hole filling, size filter, border clearing (`psa.segment.refine_mask`)
- [ ] Watershed for touching particles
- [x] Particle finding and counting: labels, contours, pixel area, perimeter, centroid (`psa.measure`), overlays (`psa.visualize`)
- [x] One-call pipeline with a single config dict (`psa.pipeline.analyze_image`)
- [ ] Size and shape: equivalent diameter, Feret diameter, circularity
- [ ] Pixel-to-micron calibration (scale bar or known reference object)
- [ ] Size distribution histogram, D10 / D50 / D90, CSV export
- [ ] Real-time mode with webcam overlay
- [ ] Simple web UI (Streamlit or Gradio)

## Project layout

```
particle-size-analyzer/
├── src/psa/            # the importable package
│   ├── __init__.py
│   ├── io.py           # load_image, to_rgb, image_info
│   ├── synthetic.py    # random-circle images with ground truth, degrade()
│   ├── preprocess.py   # to_gray, denoise, enhance_contrast, correct_background, preprocess
│   ├── segment.py      # threshold, fill_holes, clear_border, mask_iou; clean_mask, remove_small_objects, refine_mask
│   ├── measure.py      # label_mask, find_particles, basic_measurements
│   ├── visualize.py    # draw_overlay
│   └── pipeline.py     # analyze_image: load -> preprocess -> threshold -> refine -> measure
├── scripts/
│   └── make_samples.py # fills data/samples/
├── tests/              # pytest tests
├── notebooks/          # Colab notebooks, one per stage
├── data/samples/       # sample images (generated, not committed)
└── docs/               # notes
```

## How to run in Colab

1. Open a new notebook at <https://colab.research.google.com> (or open `notebooks/01_loading.ipynb` with *File → Open notebook → GitHub*).
2. In the first cell, clone and install the package:

   ```python
   !git clone https://github.com/<your-username>/particle-size-analyzer.git
   %cd particle-size-analyzer
   !pip install -q -e .
   ```

3. Make the sample images and try the loader:

   ```python
   !python scripts/make_samples.py
   from psa.io import load_image, image_info, to_rgb
   img = load_image("data/samples/synthetic_circles.png")
   print(image_info(img))
   ```

4. Clean it up for segmentation (Stage 2):

   ```python
   from psa.preprocess import preprocess, DEFAULT_CONFIG
   clean = preprocess(img)   # gray -> median -> rolling-ball background -> CLAHE
   clean = preprocess(img, {"gray": True, "denoise": {"method": "gaussian", "ksize": 5},
                            "background": {"kernel_size": 151}})   # your own settings
   ```

5. Threshold it into a binary mask (Stage 3):

   ```python
   from psa.segment import threshold, fill_holes, clear_border
   mask, t = threshold(clean)                         # Otsu; mask is uint8 0/255, t the threshold
   mask, t = threshold(clean, "triangle")             # few particles, skewed histogram
   mask, _ = threshold(clean, "adaptive", block_size=101, C=10)   # uneven lighting
   mask, t = threshold(clean, invert=True)            # dark particles on a light background
   mask = clear_border(fill_holes(mask))              # fill ring-shaped particles, drop edge-cut ones
   ```

6. Clean the mask (Stage 4):

   ```python
   from psa.segment import refine_mask, clean_mask, remove_small_objects, count_components
   mask = refine_mask(mask)                           # open 3 -> close 3 -> fill holes -> drop < 20 px -> clear border
   mask = refine_mask(mask, open_ksize=5, close_ksize=0, min_area_px=50)   # your own settings
   print(count_components(mask), "particles")
   ```

7. Count and measure every particle (Stage 5):

   ```python
   from psa.pipeline import analyze_image
   res = analyze_image("data/samples/synthetic_circles.png")      # or a NumPy image
   print(len(res.df), "particles"); res.df.head()                  # id, area_px, perimeter_px, centroid_x/y, ...
   import matplotlib.pyplot as plt; plt.imshow(res.overlay)        # outlines + ids
   res = analyze_image(img, {"polarity": "dark", "refine": {"open_ksize": 5}})   # change only what you need
   ```

## How to run locally

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
python scripts/make_samples.py
pytest
```

## Licence

Code: MIT (see `LICENSE`). Sample images: see `data/samples/SOURCES.md` after running `scripts/make_samples.py`.
