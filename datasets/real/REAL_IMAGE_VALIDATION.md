# ParticleLens — Real-image validation

**Test date:** 21 December 2026

## Dataset sources

The microscopy photographs below are third-party test inputs, not images captured for this project or training data. ParticleLens uses classical OpenCV segmentation; these inputs are used to evaluate the software on realistic images.

| Local filename | Original image and creator | License |
| --- | --- | --- |
| wheat_starch.jpg | [Wheat starch granules.JPG](https://commons.wikimedia.org/wiki/File:Wheat_starch_granules.JPG), Kiselov Yuri | Public domain |
| gold_nanorods.jpg | [Au nr mhore.jpg](https://commons.wikimedia.org/wiki/File:Au_nr_mhore.jpg), Idistrust | [CC BY-SA 3.0 Unported](https://creativecommons.org/licenses/by-sa/3.0/) |
| pollen_grains.jpg | [Pollen grains under microscope 10x.jpg](https://commons.wikimedia.org/wiki/File:Pollen_grains_under_microscope_10x.jpg), Jerfin Jijo Jeneaster | [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/) |

Source pages and their author and license metadata were checked on 21 December 2026. The source images retain their respective licenses. When distributing cropped or annotated versions of the gold nanorod image, credit Idistrust, link the source and license, identify the modifications, and release the adapted image under CC BY-SA 3.0 or a compatible license. The image license does not change the license of unrelated project code.

## Test configuration and observations

Measurements are equivalent diameters in pixels unless a physical calibration is specified. Counts are detected regions remaining after the area filter, not independently verified true particle counts. The comparison below is observational: there are no hand-annotated reference masks or reference counts for these real images.

### Wheat starch

Dark polarity, watershed seed ratio 0.75, minimum particle area 50 px².

| Mask repair | Contours count | Watershed count | Watershed mean diameter (px) | Watershed D50 (px) | Flagged regions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Off | 334 | 441 | 25.10 | 14.49 | 403 |
| On | 292 | 301 | 36.43 | 21.13 | 202 |

The original threshold mask contained numerous hollow boundaries and fragmented regions. Optional closing and hole filling made many regions more continuous. The changed count and size distribution show the effect of preprocessing, not a verified improvement in counting accuracy. Mask repair may also join nearby particles or fill genuine holes.

### Gold nanorods

Light polarity, watershed, seed ratio 0.75, minimum particle area 50 px², rod-like/irregular shape profile, hidden particle IDs, mask repair off. A selected region excluded the lower embedded scale-bar/label area; exact crop coordinates were not recorded.

| Contrast enhancement | Detected regions | Mean equivalent diameter (px) | D10 (px) | D50 (px) | D90 (px) | Flagged regions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Off | 171 | 14.53 | 8.96 | 14.18 | 18.73 | 62 |
| On (inferred from screenshot sequence) | 201 | 14.88 | 9.61 | 15.29 | 19.18 | 70 |

The contrast-enabled result was visually more complete, with more low-contrast regions outlined. Some rods remained undetected or only partly segmented, and a bright left-edge strip was still included. The increased count of 30 regions is not a measured recall or accuracy increase. The image also contains non-rod particles, and the shape profile changes warnings rather than classifying or excluding particles by shape. Hiding labels improved overlay readability. A tighter ROI would exclude the remaining strip.

### Pollen grains

Dark polarity, watershed, seed ratio 0.75; selected minimum particle area increased to isolate the large grains.

| Minimum area (px²) | Detected regions |
| ---: | ---: |
| 50 | 37 |
| 1000 | 6 |
| 5000 | 2 |

At the 5000 px² setting, the overlay separated the two large touching grains while smaller features and debris were excluded. The mean equivalent diameter and D50 were 132.77 px; D10 was 131.40 px, D90 was 134.14 px, and the PSD span was 0.021. Both retained regions had quality warnings. Watershed separation can bias size estimates in touching regions, so these should not be treated as independently validated physical dimensions. The two retained grains are not necessarily all the pollen in the photograph.

## Synthetic and automated verification

The Accuracy & Reliability Lab complements real-image inspection with eight synthetic test cases and known nominal particle geometry. At default settings, the clean-circle benchmark detected all five circles with both contour and watershed methods (mean matched diameter error about 0.95%). For the equal-overlap case, contours detected three of five and watershed detected five of five (mean matched diameter errors 23.76% and 4.95%, respectively). Both methods missed one of three unequal-overlap particles; this is an existing limitation. Diameter errors apply to centroid-matched detections only.

The existing count, diameter and statistical checks and six additional robustness tests passed in the development test environment. The six robustness tests also passed in the local Windows project terminal. The tests cover default counts, optional CLAHE, hole filling, shape warnings, hidden IDs, calibration and empty detections.

Run the robustness suite from the project root:

```powershell
python -m unittest discover -s tests -p "test_robustness.py" -v
```

## Limitations and lessons

- Preprocessing, polarity, ROI and minimum-area settings depend on the input image.
- Watershed can under-segment overlapping particles of unequal sizes or over-segment particles with multiple seeds.
- Quality warnings are rule-based indicators for review, not confidence probabilities.
- Equivalent diameter is the diameter of a circle of equal projected area. For rods, it is not the rod's length.
- Pixel measurements require calibration before being interpreted as physical sizes.
- PSD is number-based, not volume-weighted; video results are calculated independently per sampled frame.
- Quantitative validation on real photographs would require annotated reference regions and calibrated measurements.
