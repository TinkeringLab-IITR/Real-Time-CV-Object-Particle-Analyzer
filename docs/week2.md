# Week 2 · Particle instance segmentation

The analyzer uses YOLOv8s-seg to predict a separate mask for each visible particle. Measurements use original image pixels. Each row contains area, equivalent diameter, rotated rectangle dimensions, aspect ratio, confidence and a flag for particles touching an image edge.

## Evaluation

The local run used the original EMPS instance maps and a fixed confidence threshold of 0.25, NMS IoU of 0.70, image size of 640 and maximum of 600 detections. The validation and held-out test runs used identical weights and settings. The 99 test files were excluded from training and model selection.

| Metric | Watershed validation | YOLO validation | YOLO test |
|---|---:|---:|---:|
| Images | 73 | 73 | 99 |
| Reference particles | 1,610 | 1,610 | 2,608 |
| Predictions | 1,697 | 1,650 | 2,560 |
| Mean absolute count error per image | 15.22 | 2.14 | 2.20 |
| Micro instance F1 | 33.81% | 93.37% | 91.95% |
| Mean foreground IoU | 63.25% | 92.89% | 87.29% |
| Mean foreground Dice | 72.00% | 96.07% | 92.26% |
| One-to-one matches | 559 | 1,522 | 2,376 |
| Area MAE (px²) | — | 204.16 | 211.48 |
| Equivalent diameter MAE (px) | — | 1.30 | 1.51 |
| Aspect ratio MAE | — | 0.138 | 0.180 |

The baseline used automatic polarity with fixed 25-pixel seed spacing. Both methods use one-to-one matching with mask IoU strictly greater than 0.5. Foreground scores compare the union of all masks per image. Instance F1 pools true positives, false positives and missed particles across images. Measurement errors cover matched pairs only. The equivalent diameter is `2 × sqrt(area_px2 / π)`. Aspect ratio is the longer side divided by the shorter side of the minimum-area rotated rectangle. A zero short side yields a missing ratio.

The test run had 184 false positives and 232 missed particles. Counts were exact on 44 images and within two on 77. Two validation examples explain why mean error alone is incomplete. In `406975041a.png`, extra masks covered dark centres inside particles (94 predictions for 57 labels). In `9c4905d020.png`, faint particles were missed (82 for 114). The 43 training or validation annotations with disconnected parts were approximated by their largest contour during conversion. Evaluation keeps the complete original IDs.

## Reproduction

1. Use Python 3.12 in a virtual environment. Install a PyTorch and torchvision pair suitable for the device. Install `python -m pip install -r requirements-dev.txt` in that environment. The local evaluation used PyTorch 2.14.1 with CUDA 13.0 on an RTX 3050 Laptop GPU.
2. Copy `.env.example` to `.env` if needed. Set `PRIVATE_ROOT` to a folder outside Git. Put the [EMPS dataset](https://doi.org/10.1021/acs.jcim.0c01455) in `Datasets/raw/EMPS` there, with images, segmaps, train.csv, test.csv and LICENSE.
3. Notebooks 04–06 explore the dataset, establish the Watershed baseline and write the deterministic 293/73/99 split to `Datasets/splits`. Notebook 07 packages only training and validation for Colab. Notebook 08 fine-tunes YOLOv8s-seg on a T4 for up to 100 epochs. The reported run completed 100 epochs with batch 8. Colab mask mAP50 was 96.37% and mAP50–95 was 79.31% on validation polygons.
4. Keep the trained checkpoint in `PRIVATE_ROOT/weights/best.pt`. This run used SHA-256 `7a7c93b35a1d1046c420c69a053588e4365f15b030f028a8d2701eabb5d00655`. Use only trusted checkpoints.
5. Open notebook 09 or run the commands below from the repository root. Use validation to make decisions. Reserve the test split for final reporting with fixed settings.

```powershell
python -m unittest discover -s tests -v
python -m src.benchmark --split val
python -m src.benchmark --split test
```

Reports go to `PRIVATE_ROOT/experiments/module9/{val,test}`. The optional `--out` flag changes the parent directory. Each split has summary.json, images.csv, particles.csv and matches.csv. Repeating a split replaces that split's reports. The four validation previews show reference contours on the left and predictions on the right.

## Image and video inference

```python
import cv2
from src.config import get_private_path
from src.particle_model import ParticleModel

model = ParticleModel(get_private_path("weights", "best.pt"))
frame = cv2.imread("example.png")
result = model.analyze(frame)
print(result.table())
overlay = result.overlay(frame, show_ids=True)

for index, frame, result in model.video_frames("example.mp4", stride=5):
    print(index, len(result.particles))
```

The input is an 8-bit grayscale or BGR array. Convert uploaded RGB images to BGR before inference. IDs reset per frame. A particle in consecutive frames will appear in multiple tables. Tracking, unique counts across time, physical scale calibration and the Streamlit interface remain separate tasks.
