# ParticleLens — Final independent EMPS benchmark

**Evaluation date:** 22 December 2026

## Purpose and protocol

ParticleLens is a classical computer-vision prototype for particle detection and equivalent-diameter measurement. This evaluation compares four fixed segmentation profiles with annotated electron microscopy images.

The first eight EMPS test IDs were used for development and parameter selection. The next eight (IDs 9–16) were reserved for this holdout run. No per-image adjustment or matching against the reference maps was used to choose settings for the holdout. These are distinct small subsets, not the complete EMPS test split.

Run from the project root:

    python -m src.final_benchmark --split holdout --download

The benchmark uses one-to-one object matching with intersection over union (IoU) of at least 0.50. All nonzero reference instances are included, including small or clipped particles. Predicted contours below 50 px² are filtered. Precision, recall and F1 use pooled TP, FP and FN over the eight images (micro-averaging). The benchmark profiles, preprocessing, polarity heuristic and input hashes are recorded in the local protocol JSON. Threshold-based methods use automatically inferred polarity; edge-based Watershed does not require polarity.

**Source of reported results:** successful terminal run supplied by the project developer. Aggregate counts and scores below were recomputed from the reported per-image counts. This report does not independently inspect the downloaded holdout image files or their reference maps.

## Independent holdout results

Eight images; 115 annotated particle instances in total.

| Profile | TP | FP | FN | Precision (%) | Recall (%) | F1 (%) | Macro F1 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline Otsu | 53 | 82 | 62 | 39.26 | 46.09 | 42.40 | 49.69 |
| Baseline adaptive | 14 | 592 | 101 | 2.31 | 12.17 | 3.88 | 7.89 |
| Local-peak Watershed | 41 | 70 | 74 | 36.94 | 35.65 | 36.28 | 44.29 |
| Edge-based Watershed | 84 | 112 | 31 | 42.86 | 73.04 | 54.02 | 52.73 |

## Development vs. holdout F1

| Profile | Development F1 (%) | Holdout F1 (%) |
|---|---:|---:|
| Baseline Otsu | 3.25 | 42.40 |
| Baseline adaptive | 0.20 | 3.88 |
| Local-peak Watershed | 37.50 | 36.28 |
| Edge-based Watershed | 69.35 | 54.02 |

Different images and instance distributions mean scores across these subsets should not be treated as a controlled before/after change. Within the same holdout set, edge-based Watershed improved micro F1 by 11.62 percentage points over baseline Otsu. Its recall was 73.04%; it matched at least one annotated particle on every holdout image. It produced 112 false positives and missed 31 instances.

## Per-image F1 (%)

| ID | Reference count | Baseline Otsu | Baseline adaptive | Local-peak | Edge-based |
|---|---:|---:|---:|---:|---:|
| 4e13b5c5f8 | 7 | 87.50 | 4.35 | 87.50 | 93.33 |
| 5a25d179cc | 4 | 30.77 | 0.00 | 44.44 | 72.73 |
| ffae2f363e | 1 | 14.29 | 0.00 | 25.00 | 28.57 |
| e2d9d3d783 | 1 | 0.00 | 0.00 | 0.00 | 11.11 |
| 40afb05b44 | 72 | 21.82 | 0.00 | 19.23 | 68.22 |
| 516b2f0aa8 | 18 | 91.89 | 15.00 | 53.33 | 63.83 |
| c0fcfec15c | 4 | 57.14 | 0.00 | 47.06 | 61.54 |
| a880175367 | 8 | 94.12 | 43.75 | 77.78 | 22.54 |

## Interpretation and limitations

- Edge-based Watershed had the highest micro F1 on both subsets and the highest individual F1 on six of eight holdout images. On the crowded 72-instance image, it matched 44 instances, compared with 12 for baseline Otsu.
- Baseline Otsu performed better on 516b2f0aa8 and a880175367. The edge method matched all eight reference instances on the latter but reported 55 false positives. The best overall method is not the best choice for every input.
- Local-peak Watershed did not outperform the baseline Otsu profile on holdout. Adaptive thresholding generated many false positives at its frozen operating point; this is not evidence that adaptive thresholding is universally inferior.
- The holdout is small, and 72 of the 115 annotations come from a single image. Micro scores therefore reflect instance frequency, rather than treating every image equally. Macro scores are included separately.
- These scores concern object detection at an IoU criterion; F1 is not percentage measurement accuracy or a diameter-error measure. Size accuracy requires separate matched-diameter error reporting, scale calibration and attention to missed or extra detections. See the generated CSVs for available measurements; this report does not assert size accuracy or processing speed on the holdout because those values were not supplied.
- The algorithms can split textured particles, merge overlapping particles, mistake background for foreground, and miss low-contrast particles. Automatic polarity is heuristic. Edge-derived regions are candidates, not verified particles. Review the overlay and calibration before relying on reported sizes.
- There is no trained model or automatic algorithm selection. Users choose an appropriate method and may compare results. No universal segmentation accuracy is claimed.

## Reproducibility and completion

The release candidate's segmentation code is frozen for this evaluation. The development environment previously passed 28 automated tests; these verify functionality on known cases, not real-world accuracy. Holdout images must not be used for further parameter tuning and then described as unseen. If future work changes the detector, choose an additional disjoint evaluation subset before measuring it.

Local benchmark artifacts are in outputs/emps_validation/final_results/holdout/: summary.csv, per_image.csv, matches.csv and protocol.json. Retain them locally for reproducibility; raw downloaded dataset images need not be committed. This document summarizes the numerical run and limitations.

**Conclusion:** ParticleLens provides a functional, configurable classical-CV particle analysis prototype. The independent evaluation demonstrates improved overall segmentation F1 over baseline Otsu, with substantial remaining false positives and missed objects. No single method is universally reliable. Prefer edge-based Watershed for dense, well-defined particle boundaries and retain baseline Otsu for suitable high-contrast separated particles.

## Dataset attribution

B. Yildirim and J. M. Cole, *Bayesian Particle Instance Segmentation for Electron Microscopy Image Quantification*, Journal of Chemical Information and Modeling (2021), DOI: 10.1021/acs.jcim.0c01455. EMPS dataset and published split: https://github.com/by256/emps.
