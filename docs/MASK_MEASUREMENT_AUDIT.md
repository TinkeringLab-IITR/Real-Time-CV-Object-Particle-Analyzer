# Mask measurement audit

## Reproduced issue (30 December 2026)
Controlled raster discs gave the following before correction. Reference area is the number of foreground pixels, not the theoretical area of a continuous circle.

| Nominal diameter (px) | Reference mask pixels | Contour area (px²) | Old equivalent-diameter bias |
|---:|---:|---:|---:|
| 8 | 49 | 38 | -11.94% |
| 12 | 113 | 96 | -7.83% |
| 20 | 317 | 288 | -4.68% |
| 50 | 1961 | 1890 | -1.83% |

OpenCV's contour polygon connects boundary pixel centers. Its geometric area is not the number of pixels occupied by that object. Comparing it to pixel-count ground truth mixes conventions.

## Updated contract
- `segment_particles(..., return_instances=True)` returns contours, the historical preview/foreground mask, and aligned cropped instance masks. Crop origins locate each instance in the original image. No full-size mask is stored per classical particle.
- `measure_instances` counts predicted foreground pixels for equivalent diameter and area, uses mask moments for the centroid, and scales length by µm/px and area by (µm/px)².
- Measurement, real-mask matching and colored overlay receive the same instance masks. Ground truth is never substituted into a predicted mask.
- Hole pixels remain excluded unless the user explicitly enables segmentation repair. Multiple disconnected pieces can be retained within a single supplied instance mask (for future models); classical routines retain their previous contour/component selection.
- `measure_particles` retains the contour-only call signature. Without original masks, it rasterizes the external contour and marks the area source as `rasterized_contour`, an approximation that cannot recover missing holes.
- Perimeter, circularity and minimum-area rectangle are contour-based shape descriptors; the circularity calculation deliberately uses the matching polygon area, not the new pixel count. They remain approximations, particularly for tiny particles. Degenerate boundaries receive a warning.
- Classical detection selection and legacy contour-area thresholds have not been retuned. The legacy preview mask is not the same as a collection of accepted instances. Historical benchmark results remain historical and must not be compared as if evaluated with the new mask convention.
- `evaluate_masks` provides the shared one-to-one IoU evaluation for future YOLO integration and Audit Mode. It checks that measurement area matches the scored mask. The established 16 development/old holdout images are not part of the final independent 83-image evaluation.

## Acceptance tests
Run `python -m unittest discover -s tests -v` locally. Verify small disks, preserved holes, exact IoU and diameter on known masks, overlay rendering, calibration, legacy compatibility, and all four segmentation methods. Accurate measurement of a predicted mask does not imply the segmentation itself is accurate.
