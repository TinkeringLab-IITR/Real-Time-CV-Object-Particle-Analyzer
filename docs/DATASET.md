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
3. Click **Download Dataset**, choose the format **YOLOv8**, and **Download zip to computer**. You
   may need to sign in with a free Roboflow account.
4. Unzip it into `data/raw/<dataset-name>/` in this project, so that `data/raw/<dataset-name>/data.yaml`
   exists. `data/raw/` is in `.gitignore`: datasets are large, and many licences don't let us
   re-publish the photos anyway.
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

We don't put the photos into this repository. The README and the Day 9 results name the dataset and its
licence, with the credit line below. That is what CC BY asks for.

## The dataset we use

Fill this in when the dataset is chosen:

| | |
|---|---|
| Name | |
| Link (with version number) | |
| Creator | |
| Licence | |
| Downloaded on | |
| Photos (train / valid / test) | |
| Classes used | |
| Preprocessing in that version | |
| Changes we made | Outlines turned into label images by `particle_analyzer/dataset.py` |

Credit line for the README:

> *&lt;Dataset name&gt;* by *&lt;creator&gt;*, from Roboflow Universe (&lt;link&gt;), licensed under
> &lt;licence and link&gt;. Outlines converted to label images; no other changes.

### Known problems

(Write down anything odd you notice: missing outlines, stretched photos, particles cut by the edge.)
