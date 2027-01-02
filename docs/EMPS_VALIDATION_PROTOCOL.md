# Independent real-image evaluation protocol

## Dataset

Electron Microscopy Particle Segmentation (EMPS), by B. Yildirim and J. M. Cole.
- Source dataset and published split: https://github.com/by256/emps
- Paper: *Bayesian Particle Instance Segmentation for Electron Microscopy Image Quantification*, Journal of Chemical Information and Modeling (2021), https://doi.org/10.1021/acs.jcim.0c01455

This benchmark uses the first eight entries in the published EMPS test split. They were selected before seeing the ParticleLens results:

| Order | Image ID |
|---:|---|
| 1 | ddffc403e3 |
| 2 | 4d951b622f |
| 3 | 0384c4e782 |
| 4 | 9246d32fe0 |
| 5 | 22d5aab090 |
| 6 | c61a50a061 |
| 7 | 60c63e2383 |
| 8 | f77a745ba2 |

The original images and corresponding integer instance maps are downloaded into `outputs/emps_validation/images` and `outputs/emps_validation/segmaps`. All nonzero label IDs are reference instances. Images are not training data and are retained locally rather than redistributed with the repository. This is a small independent sample, not the complete EMPS benchmark.

## Frozen settings

Both threshold methods use the whole image, watershed segmentation, minimum area 50 px², watershed seed ratio 0.75, with CLAHE and mask repair disabled. Adaptive Gaussian uses a 51-pixel window and contrast offset 5. No parameters are selected using the reference masks.

For each image, a deterministic benchmark-only polarity rule uses global Otsu on the input image: select the class that occupies less of the image border. If border occupancy ties, choose the class occupying less image area. This is a simple, imperfect heuristic, applied identically for both methods. It does not replace the app's manual polarity control. Images with atypical borders, dense particles, or ambiguous foreground may receive the wrong polarity; their errors still count.

The 50 px² detection filter excludes small predicted contours, but all annotated instances remain in the reference count, including small and clipped particles. The protocol therefore measures the complete detector at the frozen operating point, not its performance on only large or isolated particles. Do not tune on these eight cases and then report the tuned results as independent validation.

## Object matching

Predicted contours are rasterized as filled regions. Intersection over union (IoU) is the shared pixel area divided by the union of prediction and reference. A prediction and reference instance can match if their IoU is at least 0.5. A deterministic maximum-cardinality bipartite matching enforces at most one prediction and one reference per match.

- True positive (TP): one matched instance.
- False positive (FP): one unmatched detected region.
- False negative (FN): one unmatched reference instance.
- Precision = TP / (TP + FP).
- Recall = TP / (TP + FN).
- F1 = 2TP / (2TP + FP + FN).

The aggregate precision, recall and F1 are computed using pooled TP/FP/FN counts across the eight images (micro-averaging). Macro F1 weights each image equally. Undefined ratios are left blank in CSV reports.

Mean diameter error uses only matched objects. Reference diameter is derived from the annotated pixel area; predicted diameter uses ParticleLens's contour area. These conventions can differ slightly, even for an exact raster overlap. A low matched size error does not compensate for missed or false detections. No physical-size calibration or volume weighting is assumed.

## Run

From the project root:

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
python -m src.real_benchmark
```

Reports in `outputs/emps_validation/results`:
- `per_image.csv`: 16 rows (eight images × two threshold methods).
- `summary.csv`: pooled and macro F1 results by method.
- `matches.csv`: IoU and diameter errors for matched instances.
- `protocol.json`: image IDs, input/reference SHA-256 hashes, chosen polarity, frozen settings, and OpenCV version.

The reference loader preserves integer IDs and stops on an unexpected non-grayscale encoding rather than silently treating different labels as one binary object. Unit tests and a synthetic end-to-end test of the expected dataset folder layout have passed in a development environment. The actual eight-image results are pending execution with the downloaded dataset.
