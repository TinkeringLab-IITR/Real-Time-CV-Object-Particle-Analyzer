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
