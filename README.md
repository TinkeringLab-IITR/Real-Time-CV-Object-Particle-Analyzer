# Calibrated object and particle analyzer

Double-click **Analyzer.bat** on Windows. Choose **Advanced lab** for the interactive multi-object example, marker calibration, particle statistics, webcam tracking and benchmark reports. The main window retains the manual workflow.

[Lab guide and benchmark results](LAB.md) | [Printable measurement board](board.svg) | [Lens calibration target](chessboard.svg)

The balanced pipeline accepted 180 of 180 structured synthetic scenes and 100 of 100 randomized scenes. Physical accuracy and live webcam performance still require independent measurement.

# Initial Proposal: Calibrated Object Sizing with a Fixed Camera



## Problem

A camera can show that one object looks bigger than another, but pixel width alone does not tell us the real size. I want to build a tool that estimates the length and width of flat objects in millimetres and shows how close those estimates are to measurements taken by hand.



## Proposed approach

I will place a ruler and the objects on the same flat surface, with the camera fixed directly above them. I will use two ruler marks to calculate the scale. For example, if 50 mm spans 200 pixels, the scale is 0.25 mm per pixel. If the camera moves or its resolution changes, I will recalibrate before reporting measurements.



I will use Python and OpenCV to separate the objects from a contrasting background and find their outlines. For each object, I will fit a rotated rectangle around its outline so that turning a flat rectangular object on the table does not inflate its measured width. I will convert the two side lengths from pixels to millimetres and display them on the image. I will start with a still photo and add live webcam measurements once that works.



## Validation

I will measure the length and width of three flat objects by hand, then compare those measurements with the program's estimates. I will repeat the test with each object turned at a different angle on the table and report the mean absolute error in millimetres. For the webcam version, I will also measure processing time per frame on my laptop and note how a lighting change affects the results.



## Demo and limitations

The demo will show a known-size object, its estimated dimensions, and the ruler measurement side by side. The first version will focus on separated objects on a flat surface. Touching objects, tilted camera views, and objects at different heights are outside the initial scope because they can make the measurements unreliable.


## Windows analyzer

Double-click **Analyzer.bat** with Python 3.12 and Tkinter installed. The launcher uses a local virtual environment and installs OpenCV and NumPy on first use. The original proposal above describes the experiment. Physical accuracy and live camera performance remain unverified.

### Short demo

1. **Demo** opens the original CV-test.jpg from the parent directory if available. Only the exact local test file gets preset marks. The marks are approximate and editable via **Undo** or **Reset**. The yellow pen spans 818 px. Assuming 145 mm gives 145 / 818 = 0.17726 mm per pixel. The green 112 px box edge gives 19.85 mm. This checks arithmetic only.
2. **Reset** clears the marks. Enter the reference length first. Click both reference endpoints, then both ends of one object edge. The program measures straight-line distances in original image coordinates. Click another pair to reuse calibration. Maximize the window for finer placement. **Save PNG** saves the annotated preview locally.
3. **Open image** loads another still. Use a matte plain background, a flat ruler and separated rectangular objects. Keep the camera parallel to the table. Calibrate between widely spaced ruler marks. Select **Outlines** after calibration. The checkbox switches foreground polarity.
4. OpenCV smooths grayscale intensities, applies Otsu thresholding and fits minimum-area rotated rectangles. Yellow boxes are candidates. Click a box only if it follows one entire object tightly. Green shows the selected estimate. Red indicates a rejection. Tiny regions may disappear. Toggle **Outlines** off for manual measurement.

Reject merged objects, shadow boundaries, missed corners, partial objects and boxes around printed details. Even a clean yellow rectangle can be two touching objects. A patterned surface such as the demo background can confuse thresholding. Tilt changes scale across the image. Raised objects appear larger than a reference on the table. A single scale cannot correct perspective or lens distortion.

### Physical validation

Measure three flat rectangles independently with a ruler or calipers. Record both sides before viewing predictions. Photograph each at two orientations with the same setup. For each verified outline choose **Validate**, identify the object and angle, then enter both physical dimensions in mm. Log each pose once. Record failed detections separately with the reason and number attempted. Never enter zero for a missing detection.

The session CSV under results contains the scale, sorted estimated and true dimensions, absolute errors in mm and detection time in ms. The summary averages all absolute side errors equally (12 errors for six successful poses). Mean detection time covers preprocessing through rectangle fitting for logged samples, excluding capture, clicks and display. A new session starts a fresh report. Keep different experiments separate.

### Fixed camera

After validating the still setup, choose **Camera** and calibrate again. **Outlines** updates candidates and detection time per frame. Click a candidate to freeze and measure, or choose **Freeze** and mark an edge manually. Restarting capture clears calibration. Reset after any camera movement, zoom or resolution change. Repeat under changed lighting and compare errors, missed outlines and detection times. Camera checks so far use simulated frames only.

### Tests

To reproduce the Windows workflow from the repository root, use Python 3.12 with Tkinter and an interactive desktop. In PowerShell run

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe check_ui.py
.\.venv\Scripts\python.exe benchmark.py
```

The optional local photo test skips when the file is absent. The UI test always starts without a demo photo, generates a still image and simulates a webcam. The benchmark replaces the CSV and JSON files under `results/synthetic` and `results/stress`. Save prior runs elsewhere if needed.

The standard unittest suite in test_analyzer.py covers scaling, invalid references, local photo decoding when available, rotated rectangles, polarity, rejected shapes and side errors. Running check_ui.py in the same environment exercises hidden Tk controls, temporary synthetic validation and a mock camera. Synthetic measurements are excluded from physical results.
