# ParticleLens — Adaptive thresholding development checks

Date: 22 December 2026

## Motivation

Global Otsu thresholding can miss particles whose intensity is close to the global background distribution. Adaptive Gaussian thresholding uses a local weighted mean. This adds an alternative preprocessing mode rather than replacing the existing Otsu default.

The same preprocessing is available in image analysis, video analysis, algorithm comparison, the accuracy lab, and watershed threshold sensitivity analysis. For dark foreground the local contrast offset is positive; for bright foreground the sign is reversed so a uniform background is not interpreted as a particle.

## Controlled comparison

Two additional synthetic stress cases contain five circular particles of known nominal size and location on a strong brightness gradient. One uses dark foreground and the other reverses the image polarity. These are intentionally constructed development tests and are not independent real-image validation.

Settings: watershed, 50 px² minimum area, seed threshold 0.75, CLAHE and mask repair off; adaptive window 51 px and contrast offset 5. Pixel measurements.

| Synthetic stress case | Threshold | Detected | Matched | Missed | Unmatched | F1 (%) | Mean matched diameter error (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Strong gradient, dark | Otsu | 3 | 2 | 3 | 1 | 50.00 | 12.17 |
| Strong gradient, dark | Adaptive | 5 | 5 | 0 | 0 | 100.00 | 4.00 |
| Strong gradient, bright | Otsu | 3 | 2 | 3 | 1 | 50.00 | 12.17 |
| Strong gradient, bright | Adaptive | 5 | 5 | 0 | 0 | 100.00 | 4.45 |

## Trade-offs

With the same settings, the Gaussian-noise case produced five detections with Otsu but 56 detections with adaptive thresholding. Both matched five reference particles, yielding F1 scores of 100% and approximately 16.39% respectively.

For equal-size overlapping circles, both methods detected and matched all five reference particles, but mean matched diameter error increased from 4.95% with Otsu to 35.08% with adaptive thresholding. Accurate counting alone is therefore not enough to establish accurate size measurement.

Otsu remains the default. Adaptive thresholding is optional; its local window should be chosen with reference to typical particle width and the local contrast offset trades sensitivity against noise. A small window may produce hollow or fragmented regions.

## Metrics and verification

Precision = matched detections / total detections; recall = matched detections / reference count; F1 = 2 × matched detections / (total detections + reference count). Undefined precision is reported as missing when there are no detections. These metrics use the lab's existing one-to-one centroid matching rule, not mask intersection-over-union. Diameter errors are computed only for matched objects, so missed and unmatched objects are reported separately.

All 12 robustness/adaptive unit tests passed in the development test environment (Python 3.12, OpenCV 5.1, Streamlit 1.68). The three existing count, measurement, and statistical test scripts also passed on generated synthetic sample images. Widget-level integration checks covered threshold comparison, ROI, 20 benchmark rows, seven sensitivity rows, and a synthetic video with six sampled frames.

Local Windows testing and independent real-microscopy evaluation remain pending. These synthetic results do not establish a real-world accuracy percentage.
