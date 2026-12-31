# Stage 1 commit plan

Run from the repo root after creating an empty GitHub repo called `particle-size-analyzer`.

```bash
git init -b main
git remote add origin https://github.com/<your-username>/particle-size-analyzer.git
```

| # | Files | Commit message |
|---|---|---|
| 1 | `README.md`, `LICENSE`, `.gitignore` | `chore: initial README, MIT licence and .gitignore` |
| 2 | `requirements.txt`, `pyproject.toml`, `data/samples/.gitkeep` | `build: add packaging config and dependencies` |
| 3 | `src/psa/__init__.py`, `src/psa/io.py`, `tests/test_io.py` | `feat(io): load_image, to_rgb, to_display_uint8, image_info with tests` |
| 4 | `src/psa/synthetic.py`, `scripts/make_samples.py`, `tests/test_synthetic.py` | `feat(data): synthetic circle generator with ground truth and sample fetcher` |
| 5 | `notebooks/01_loading.ipynb` | `docs(notebook): 01 loading images in Colab` |
| 6 | `docs/stage1_concepts.md`, `docs/commit_plan.md` | `docs: stage 1 concept notes` |

```bash
git add README.md LICENSE .gitignore && git commit -m "chore: initial README, MIT licence and .gitignore"
git add requirements.txt pyproject.toml data/samples/.gitkeep && git commit -m "build: add packaging config and dependencies"
git add src/psa/__init__.py src/psa/io.py tests/test_io.py && git commit -m "feat(io): load_image, to_rgb, to_display_uint8, image_info with tests"
git add src/psa/synthetic.py scripts/make_samples.py tests/test_synthetic.py && git commit -m "feat(data): synthetic circle generator with ground truth and sample fetcher"
git add notebooks/01_loading.ipynb && git commit -m "docs(notebook): 01 loading images in Colab"
git add docs/ && git commit -m "docs: stage 1 concept notes"
git tag m1 && git push -u origin main --tags
```


Every commit leaves the repo in a working state: `pytest` passes from commit 3 on.

---

# Stage 2 commit plan (pre-processing)

Run from the repo root on top of the Stage 1 commits (tag `m1`).

| # | Files | Commit message |
|---|---|---|
| 1 | `src/psa/synthetic.py` | `feat(data): degrade() adds noise, vignetting, low contrast and glare to clean images` |
| 2 | `src/psa/preprocess.py`, `tests/test_preprocess.py` | `feat(preprocess): to_gray, denoise, enhance_contrast, correct_background, preprocess with tests` |
| 3 | `notebooks/02_preprocessing.ipynb` | `docs(notebook): 02 pre-processing with before/after images and histograms` |
| 4 | `docs/stage2_concepts.md`, `docs/commit_plan.md`, `README.md`, `src/psa/__init__.py`, `pyproject.toml` | `docs: stage 2 concept notes, README and version 0.2.0` |

```bash
git add src/psa/synthetic.py && git commit -m "feat(data): degrade() adds noise, vignetting, low contrast and glare to clean images"
git add src/psa/preprocess.py tests/test_preprocess.py && git commit -m "feat(preprocess): to_gray, denoise, enhance_contrast, correct_background, preprocess with tests"
git add notebooks/02_preprocessing.ipynb && git commit -m "docs(notebook): 02 pre-processing with before/after images and histograms"
git add docs/stage2_concepts.md docs/commit_plan.md README.md src/psa/__init__.py pyproject.toml && git commit -m "docs: stage 2 concept notes, README and version 0.2.0"
git tag m2 && git push -u origin main --tags
```

`pytest` passes after every Stage 2 commit (50 tests from commit 2 on).

---

# Stage 3 commit plan (thresholding / segmentation)

Run from the repo root on top of the Stage 2 commits (tag `m2`). Small steps: each commit adds one idea, and `pytest` passes after every one.

| # | Files | Commit message |
|---|---|---|
| 1 | `src/psa/segment.py` | `feat(segment): threshold() with otsu, triangle, adaptive and manual methods and an invert flag` |
| 2 | `tests/test_segment.py` | `test(segment): output contract, OpenCV agreement, worked examples, uneven and sparse images` |
| 3 | `docs/stage3_concepts.md` | `docs: stage 3 concept notes (masks, Otsu maths, triangle, adaptive, failure cases)` |
| 4 | `notebooks/03_threshold.ipynb` | `docs(notebook): 03 thresholding with method grid, histograms and threshold lines` |
| 5 | `docs/commit_plan.md`, `README.md`, `src/psa/__init__.py`, `pyproject.toml` | `docs: README for stage 3 and version 0.3.0` |

```bash
git add src/psa/segment.py && git commit -m "feat(segment): threshold() with otsu, triangle, adaptive and manual methods and an invert flag"
git add tests/test_segment.py && git commit -m "test(segment): output contract, OpenCV agreement, worked examples, uneven and sparse images"
git add docs/stage3_concepts.md && git commit -m "docs: stage 3 concept notes (masks, Otsu maths, triangle, adaptive, failure cases)"
git add notebooks/03_threshold.ipynb && git commit -m "docs(notebook): 03 thresholding with method grid, histograms and threshold lines"
git add docs/commit_plan.md README.md src/psa/__init__.py pyproject.toml && git commit -m "docs: README for stage 3 and version 0.3.0"
git tag m3 && git push -u origin main --tags
```

`pytest` passes after every Stage 3 commit (84 tests from commit 2 on; commit 1 adds code with no new tests, so the 50 earlier tests still pass).

**Using the GitHub web editor instead of git:** do the same five steps in the same order. For each row, open the folder on github.com, choose *Add file → Upload files* (or *Create new file* and paste), add only that row's files, and paste the commit message into the *Commit changes* box. For the tag, use *Releases → Draft a new release → Choose a tag → type `m3` → Create new tag*.

---

# Stage 4 commit plan (morphological clean-up)

Run from the repo root on top of the Stage 3 commits (tag `m3`). `pytest` passes after every commit.

| # | Files | Commit message |
|---|---|---|
| 1 | `src/psa/segment.py` | `feat(segment): make_kernel, morph, clean_mask, remove_small_objects, count_components and refine_mask` |
| 2 | `tests/test_morphology.py` | `test(segment): kernels, erosion/dilation by hand, opening/closing properties, size bias, refine_mask` |
| 3 | `docs/stage4_concepts.md` | `docs: stage 4 concept notes (structuring elements, opening vs closing, size bias, border bias)` |
| 4 | `notebooks/04_morphology.ipynb` | `docs(notebook): 04 morphology with step-by-step masks and count vs kernel size` |
| 5 | `docs/commit_plan.md`, `README.md`, `src/psa/__init__.py`, `pyproject.toml` | `docs: README for stage 4 and version 0.4.0` |

```bash
git add src/psa/segment.py && git commit -m "feat(segment): make_kernel, morph, clean_mask, remove_small_objects, count_components and refine_mask"
git add tests/test_morphology.py && git commit -m "test(segment): kernels, erosion/dilation by hand, opening/closing properties, size bias, refine_mask"
git add docs/stage4_concepts.md && git commit -m "docs: stage 4 concept notes (structuring elements, opening vs closing, size bias, border bias)"
git add notebooks/04_morphology.ipynb && git commit -m "docs(notebook): 04 morphology with step-by-step masks and count vs kernel size"
git add docs/commit_plan.md README.md src/psa/__init__.py pyproject.toml && git commit -m "docs: README for stage 4 and version 0.4.0"
git tag m4 && git push -u origin main --tags
```

`pytest` passes after every Stage 4 commit (133 tests from commit 2 on; commit 1 adds code only, so the 84 earlier tests still pass).

**GitHub web editor:** same five rows in the same order (*Add file → Upload files*, one row per commit, paste the message). Tag: *Releases → Draft a new release → Choose a tag → `m4` → Create new tag*.

---

# Stage 5 commit plan (contours, counting, area)

Run from the repo root on top of the Stage 4 commits (tag `m4`). `pytest` passes after every commit.

| # | Files | Commit message |
|---|---|---|
| 1 | `src/psa/measure.py`, `requirements.txt`, `pyproject.toml` | `feat(measure): label_mask, find_particles and basic_measurements (pandas table)` |
| 2 | `src/psa/visualize.py`, `src/psa/pipeline.py` | `feat(pipeline): draw_overlay and analyze_image with one config dict` |
| 3 | `tests/test_measure.py`, `tests/test_pipeline.py` | `test: counting, Pick's theorem, centroids vs answer key, pipeline configs` |
| 4 | `docs/stage5_concepts.md`, `notebooks/05_contours.ipynb` | `docs: stage 5 concepts and notebook 05 (labels, contours, shoelace, answer-key check)` |
| 5 | `docs/commit_plan.md`, `README.md`, `src/psa/__init__.py` | `docs: README for stage 5 and version 0.5.0` |

Commit 1 takes the final `pyproject.toml` (pandas dependency and version 0.5.0). In Colab, run `!pip install -q -e .` again after pulling commit 1 so pandas is installed.

```bash
git add src/psa/measure.py requirements.txt pyproject.toml && git commit -m "feat(measure): label_mask, find_particles and basic_measurements (pandas table)"
git add src/psa/visualize.py src/psa/pipeline.py && git commit -m "feat(pipeline): draw_overlay and analyze_image with one config dict"
git add tests/test_measure.py tests/test_pipeline.py && git commit -m "test: counting, Pick's theorem, centroids vs answer key, pipeline configs"
git add docs/stage5_concepts.md notebooks/05_contours.ipynb && git commit -m "docs: stage 5 concepts and notebook 05 (labels, contours, shoelace, answer-key check)"
git add docs/commit_plan.md README.md src/psa/__init__.py && git commit -m "docs: README for stage 5 and version 0.5.0"
git tag m5 && git push -u origin main --tags
```

`pytest` passes after every Stage 5 commit (178 tests from commit 3 on).

**GitHub web editor:** same five rows in order (*Add file → Upload files*, one row per commit). Tag: *Releases → Draft a new release → Choose a tag → `m5` → Create new tag*.
