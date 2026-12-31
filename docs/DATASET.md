# Datasets: choosing one, downloading it, and the licence

The synthetic images (Day 2) tell us whether the code is right. Real photos, outlined by a person,
tell us whether it works on things a microscope actually sees: corners, texture, shadows, dirt. Days 8
and 9 need such a dataset.

## What to look for

Search [Roboflow Universe](https://universe.roboflow.com) for words like *particle*, *powder*,
*crystal*, *grain*, *sand*, *microplastic*, *bubble* or *microscopy*. A good dataset for this project:

1. **Is an instance segmentation project, with outlines (polygons) and not only boxes.** The project
   page says "Instance Segmentation". A box says where a particle is, not how large it is. The loader
   refuses box labels with a clear message.
2. **Outlines every particle in each photo**, not only a few. Otherwise every unlabelled particle
   counts as a mistake on Day 9.
3. **Has particles of at least ~15 pixels across**, and a few hundred of them in total.
4. **Looks like our use case**: particles on a plain background, seen from above.
5. **Has a licence that allows use** (see below). If the page shows no licence, don't use it.

A scale in µm is *not* needed: methods are compared in pixels, and calibration is a separate step.

## Downloading it in the right format

1. Open the dataset page and choose a **version**. Look at its *Preprocessing* list. If it says
   **"Resize: Stretch to 640×640"** (very common), the photos were squashed: circles became ellipses
   and every size changed. Prefer a version with "Fit (black edges)" or no resize. If only stretched
   versions exist, note it under "Known problems" below; sizes on Day 9 are then compared on the
   stretched photos, which is still fair between methods, but not with the real particles.
2. *Augmentations* (flips, rotations, brightness) only apply to the training part. That is fine.
3. Click **Download Dataset**, choose a format, and **Download zip to computer**. You may need to
   sign in with a free Roboflow account. In the format list, **YOLOv8 is sometimes listed only under
   "Convert To Object Detection"**, which turns every outline into a box. Then choose **COCO
   Segmentation** (first in the list) and convert it, as in step 4b.
4. Unzip it into `data/raw/<dataset-name>/` in this project, so that `data/raw/<dataset-name>/data.yaml`
   exists. `data/raw/` is in `.gitignore`: datasets are large, and many licences don't let us
   re-publish the photos anyway.
   4b. For a COCO Segmentation export, unzip it anywhere and convert it into the YOLO layout:

   ```bash
   python -m scripts.convert_coco <export>/train/_annotations.coco.json data/raw/<dataset-name> --valid 0.2
   ```

5. Check it:

   ```bash
   python -m scripts.dataset_summary data/raw/<dataset-name>
   ```

   This prints the class names, the number of photos and particles in each part, and their sizes in
   pixels. If a class is not a particle (a scale bar, a label), pass only the particle class numbers
   to `load_dataset(..., classes={0})`.

No real dataset yet? Make a synthetic one in exactly the same format:

```bash
python -m scripts.make_synthetic_dataset data/raw/synthetic --images 40
python -m scripts.dataset_summary data/raw/synthetic
```

## Licence notes

Every Roboflow Universe dataset shows its licence on its page. Read it there; don't assume one. The
common ones:

| Licence | May we use it? | What we must do |
|---|---|---|
| **CC BY 4.0** | Yes, also to change it and to share results | Give credit: the creator's name, the dataset's title and link, a link to the licence (creativecommons.org/licenses/by/4.0), and say if we changed it (e.g. "converted to masks, resized"). |
| **CC0 / Public Domain** | Yes | Nothing required. Credit the creator anyway, it is good practice. |
| **MIT** | Yes | Keep the copyright and licence notice with any copy we share. |
| **CC BY-NC** (non-commercial) | For this student project, yes | As CC BY, and the results may not be sold. |
| **No licence shown / "Private"** | **No** | Pick another dataset. No licence means all rights reserved. |

Only put photos into this repository if the licence allows sharing them (CC BY and CC0 do; "no
licence" does not), and always with the credit line. The dataset below is CC BY 4.0, so its export is
kept in `data/powder-sem/` with an `ATTRIBUTION.md` next to it: that way the tests, the scheduled
builds and the deployed app can all reach it without a manual download.

## The dataset we use

| | |
|---|---|
| Name | particleSegmentation |
| Link (with version number) | https://universe.roboflow.com/particleresearch/particlesegmentation-ifufn (forked; our version 1) |
| Creator | particleResearch |
| Licence | CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/) |
| Downloaded on | 21 Dec 2026, as "COCO Segmentation" |
| What it shows | Scanning electron microscope (SEM) photos of metal powders: round, satellite-covered and jagged particles |
| Photos | 127 (all "train" in the export; we split 102 train / 25 valid, seed 0) |
| Particles outlined | 7086, 3 to 351 per photo |
| Photo sizes | 1024×768 (122 photos), 1536×1024 (5 photos) |
| Classes used | "Powder" (class 0). Roboflow's extra category "particle-XSeX" is unused and dropped |
| Preprocessing in that version | None (no resize, no augmentation) |
| Changes we made | Outlines converted to YOLO label files and label images; photos copied unchanged |

Where it is: the export in `data/powder-sem/` (in git), converted with

```bash
python -m scripts.convert_coco data/powder-sem/train/_annotations.coco.json data/raw/powder-sem --valid 0.2
python -m scripts.dataset_summary data/raw/powder-sem
```

Credit line for the README:

> *particleSegmentation* by *particleResearch*, from Roboflow Universe
> (https://universe.roboflow.com/particleresearch/particlesegmentation-ifufn), licensed under
> CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Outlines converted to label images; no
> other changes.

### Known problems

- **No µm scale in the labels.** Some file names give the magnification (250x, 500x, 1000X), but not
  the µm per pixel. Day 9 compares methods in pixels, which needs no scale; for sizes in µm a photo's
  scale bar must be read with the calibration tool (Day 6).
- **Very small outlines.** 36 outlines are under 5 pixels across and 307 under 15. Our classical
  pipeline drops specks that small on purpose, so Day 9 should report errors with and without them.
- **Overlaps.** 162 outlines are more than 10% covered by another (particles lying on each other).
  The later outline wins where they overlap, as for every dataset.
- **Particles cut by the photo edge** are outlined too. Our measurement drops edge particles, so
  Day 9 must drop them from the hand labels as well before counting.
- **Similar photos in both parts.** The photos come in series from the same powder (HP743, Cu, Rec,
  RHA, ...). A random split puts photos of one powder in both parts, so a model trained on train/
  will look a little better on valid/ than on a truly new powder.

