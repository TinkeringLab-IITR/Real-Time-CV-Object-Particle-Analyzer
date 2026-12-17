# Measurement lab

## Dashboard

The left pane shows the source image. Click a green outline in the right pane or select its table row to highlight it in amber. The table lists the long and short sides, projected area, equivalent diameter and circularity. Red outlines are excluded. The processing chart shows up to 120 observations. A still starts with one dot. The adjacent histogram counts equivalent diameters in six bins. The exported histogram uses eight bins.

Choose **Calibrate > Guided setup** for help with markers or manual clicks. Automatic calibration shows the largest alignment residual in pixels. A manual fit requires an independent scale check. When calibration fails, the table clears and exports are blocked. The Tests menu contains all three benchmark options.

**Export report** freezes live video and writes a standalone HTML report with the source image and processed result embedded. **Open last report** opens it locally. Use the browser print dialog to save a PDF. Review both images before sharing because the report contains the original frame.

## One-minute demo

1. Launch Analyzer.bat and select **Advanced lab**. The built-in synthetic scene has two dark rectangles and three discs. Four ArUco markers locate the measurement plane. The preview shows the rectified central region.
2. Select **Rectangles**. Check two green candidate outlines and the red rejections. The large axis-aligned rectangle is designed to measure 60 by 30 mm.
3. Switch to **Particles**. This counts all five separated shapes. **Show mask** reveals the segmentation. Turn it off before **Export report** to save a colour overlay. Inspect objects.csv, distribution.png and report.json in the timestamped results folder.
4. Run **Synthetic test** for the structured experiment or **Stress test** for the randomized set. Inspect trials.csv for failures and summary.json for common-case comparisons. These buttons run asynchronously. Running the benchmark module directly checks both sets against regression thresholds.
5. Close the lab to return to the original ruler, pen and manual validation interface. The patterned pen photo has no markers and is unsuitable for the automatic board workflow.

## Physical setup

Print [board.svg](board.svg) on A4 landscape at actual size with browser headers and margins disabled. The SVG page is 260 by 200 mm. Measure both inner gaps between the black markers. They must be 200 mm across and 140 mm down. Disable fit-to-page scaling. Keep the sheet flat and the four codes uncovered. Use thin matte samples and leave clear space along the entire central region's boundary. Check print scale independently before collecting data.

Use **Open** for a board photograph or **Camera** to start the selected webcam. **Freeze** retains the current image and releases the device. The lab locates four markers on each live frame. A missing marker or excessive geometric residual suppresses measurements. **4 corners** freezes a frame and accepts manual clicks in top-left, top-right, bottom-right, bottom-left order on an actual 200 by 140 mm rectangle. Clicking four arbitrary points yields incorrect measurements. Choose **4 corners** again to retry.

For lens correction print [chessboard.svg](chessboard.svg) flat. Take at least eight sharp, varied views from the same camera at the operating resolution, focus and zoom. Include oblique poses and the edges of the frame. Use **Lens fit** to select the photographs together. The app fits 9 by 6 inner corners, rejects RMS reprojection error over 1 pixel and saves a local NPZ profile. Use **Load lens** to restore it. Check a separate known length near the image centre and edges. Low reprojection error alone cannot certify measurement accuracy. The profile stays active until cleared or the example is loaded. The batch benchmark uses raw photos independently of interactive lens settings.

## How it works

```mermaid
flowchart LR
  A[Photo or camera] --> B[Optional lens correction]
  B --> C[Four markers or four clicks]
  C --> D[800 by 560 rectified plane]
  D --> E[Segment and filter contours]
  E --> F[Shape metrics and tracking]
  F --> G[Overlay and local reports]
```

- **Calibration** uses 16 marker corners to fit a homography and checks maximum reprojection residual against 3 pixels. The central 800 by 560 pixel image has a nominal scale of 0.25 mm/px. Rectification does not create extra optical detail. Only coplanar points share the mapping.
- **Segmentation** uses Balanced for smooth illumination gradients over a clear border, Otsu for uniform scenes, Adaptive for local contrast and Canny for closed boundaries. Balanced estimates a linear background from border samples. The mask can expose shadows or split objects. Light on dark reverses intensity before segmentation.
- **Geometry** uses minimum-area rotated rectangles, contour area, border distance, solidity and rectangularity. Red candidates are excluded. Tiny components below the area threshold are ignored. Green candidates still need visual review. A shadow, merged objects or a printed pattern can pass these checks.
- **Particles** measures outer silhouettes. Area is projected area in square millimetres. Equivalent diameter is sqrt(4 area / pi), circularity is 4 pi area / perimeter squared, and aspect ratio is long over short side. Holes are filled by the external-contour model. The histogram covers accepted silhouettes in the exported frame. The lab cannot resolve touching particles reliably.
- **Tracking** matches each ID at most once per frame using displacement and size gates. Up to four missed frames are tolerated. Long and short sides are exponentially smoothed with 35% weight on the newest observation. IDs can switch at crossings. The displayed count is per frame. Diameter and area use current contours.
- **Timing** in the lab covers calibration, segmentation and tracking of successful frames. Rolling p95 uses up to 120 observations. Live FPS uses the interval between processed frames including display and capture delays. Camera performance needs separate hardware testing.
- **Configuration** in settings.json controls the lab camera index and minimum rectified contour area in pixels. Export and benchmark events are recorded locally in results/events.jsonl. Original photos stay outside version control.

## Independent validation

Start with three independently measured, flat rectangular objects at two angles each. Record dimensions before observing predictions. Use one object per board photograph. Keep the photos and a copy of measurements-template.csv together outside Git. Fill each row with a unique filename and two positive millimetre values. Use descriptive filenames encoding object, orientation, lighting and camera pose. Select **Test CSV**. The fixed comparison always runs the same three methods regardless of the preview controls.

For a larger study cross ten objects with three rotations, three illumination conditions and two viewpoints. Preserve all attempts and describe acquisition failures. Check overlays for plausible but incorrect detections. Review absolute error by position and object size. Shadows can extend contours, tilt reduces sampling density, and height above the board introduces parallax. Benchmark acceptance means exactly one candidate passed the filters. Review it against the object before making detection claims.

## Synthetic experiment

The structured set crosses ten nominal sizes, three rotations, three brightness ramps and two projections. The second set uses seed 20261214 for 100 additional rectangles with randomized dimensions, placement, rotation, warp, lighting and noise plus a blur filter. Both sets use the same idealized marker renderer. The structured set informed algorithm development. Neither set establishes physical precision.

| Method | Accepted of 180 | MAE on accepted (mm) | MAE on common 132 (mm) | Stress accepted of 100 | Stress MAE (mm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Top-edge scale and Otsu | 132 | 5.075 | 5.075 | 99 | 5.452 |
| Homography and Otsu | 144 | 0.245 | 0.248 | 100 | 0.301 |
| Homography and balanced illumination | 180 | 0.260 | 0.263 | 100 | 0.320 |

The single-scale baseline uses the upper 200 mm edge as its sole scale reference. All methods detect the same marker layout. Rectification removes perspective-dependent scale variation. Background correction added 36 accepted cases over rectified Otsu at the cost of extra processing and slightly higher common-case error.

MAE averages absolute errors across both sorted sides on accepted trials. RMSE takes the square root of mean squared side error. MAPE averages absolute error divided by the corresponding true side, expressed as a percentage. Paired metrics restrict comparison to scenes accepted by all methods. Processing time includes failed attempts and covers marker detection through geometry, excluding scene generation, file I/O, rendering and webcam capture. Processing FPS is reciprocal mean latency. The two-thread Windows run used Python 3.12.2, OpenCV 4.14.0 and NumPy 2.5.5. Balanced processing averaged 31.1 ms with p95 46.1 ms on the 180 structured scenes. Timings depend on hardware and load.

## Maintenance

Follow the [Windows test sequence](README.md#tests) to run both benchmark datasets. In each output folder, check `trials.csv` for rejected cases and `summary.json` for the paired errors. These benchmarks require neither a local photograph nor camera access. Manual validation CSV rows identify the input by filename, `webcam` or `memory` for unnamed frames. Reset clears measurements but keeps the current input and session history.

The original measurement.py and analyzer.py implement the introductory workflow. vision.py owns calibration, segmentation and tracking. lab.py handles the advanced interface and export. benchmark.py generates paired trials. The Windows workflow for PRs targeting Harshit-JR runs unit tests, simulated interface checks and benchmark regression checks. The balanced method must accept at least 90% of each synthetic set with accepted MAE at most 1 mm. These are regression guardrails for this renderer only.

## VisionMetrix controls

Roll the wheel over either image to zoom around the pointer. Hold the right mouse button and drag to pan. **Fit both** restores the full images. Drag a gap between panels to resize them. **F11** toggles fullscreen and **Escape** leaves it. Hover over the chart for values. Live FPS is unavailable for still images and frozen frames.
