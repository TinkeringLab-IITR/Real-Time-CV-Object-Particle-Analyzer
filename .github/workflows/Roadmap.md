# Roadmap

Do the phases in order. Each one ends with a check that must pass before moving on.

## Phase 0: Setup
- Create the GitHub repo and add LICENSE, README.md and this file.
- Create a virtual environment.
- Install `ultralytics opencv-python numpy pandas plotly streamlit`.

**Done when:** `import cv2` and `from ultralytics import YOLO` run without errors.

## Phase 1: OpenCV baseline
- Grayscale, blur, Otsu threshold, morphological opening.
- Distance transform and watershed to split touching particles.
- Draw contours and number each particle.

**Watch:** [DigitalSreeni: grain size analysis with watershed](https://www.youtube.com/watch?v=e69JGAtA5gA) and [cell nuclei with watershed](https://www.youtube.com/watch?v=AsTvGxuiqKs)

**Done when:** the overlay looks right on 3 clear images.

## Phase 2: Measurements (Milestone 1)
- Area: A (px), or A × s² (µm²), where s is microns per pixel.
- Equivalent diameter: d = √(4A/π), then multiply by s.
- Aspect ratio: long side / short side of `cv2.minAreaRect`.
- Get s from the image's scale bar: known length in µm / length in pixels.
- Drop tiny noise blobs, and flag particles cut off by the image edge.
- Save a CSV and report D10, D50, D90.

**Watch:** the Phase 1 videos cover measuring regions and exporting results.

**Done when:** on 3 images, the count and a few diameters are compared with hand measurements and the errors are written down.

## Phase 3: YOLOv8-seg
- First run the stock model once to learn the API. It will not reliably find particles.
- Choose a dataset. Candidates, both listed as CC BY 4.0:
  - [particleSegmentation](https://universe.roboflow.com/particleresearch/particlesegmentation-ifufn) (127 images, powder)
  - [kod](https://universe.roboflow.com/scanning-electron-microscopy/kod-acsgq) (531 SEM images)
- Inspect the labels before training. Keep near-identical images in the same split.
- Fine-tune `yolov8n-seg.pt` on a free Google Colab GPU and save `best.pt`.

**Watch:** [Ultralytics: run pre-trained segmentation](https://www.youtube.com/watch?v=o4Zd-IeMlSY), then [Roboflow: train YOLOv8 segmentation on custom data](https://www.youtube.com/watch?v=pFiGSrRtaU4)

**Done when:** YOLO and watershed have been compared on the same unseen images.

## Phase 4: Streamlit dashboard (Milestone 2)
- Sidebar: upload, method (watershed or YOLO), µm per pixel, confidence, minimum size.
- Main page: original and overlay, count, size table, histogram, cumulative curve, CSV download.
- Keep analysis code in `analyzer/`, separate from `app.py`.

**Watch:** [Build a Python dashboard in 10 minutes](https://www.youtube.com/watch?v=O8RvR789WUA)

**Done when:** a new image goes from upload to CSV without touching code.

## Phase 5: Video
- Read frames with `cv2.VideoCapture` and analyze every Nth frame.
- Update the overlay and charts as frames are processed.
- Report sizes per frame. Adding up all frames would count the same particle repeatedly unless tracking is added.

**Done when:** a short clip plays with live-updating charts.

## Phase 6: Testing
- Test 5–10 images: clean, noisy, overlapping, uneven lighting, very small particles, irregular shapes.
- Record count error and diameter error for both methods.
- Write down limitations. For example, a 2D image cannot measure the hidden part of an overlapped particle.

**Done when:** the results table and limitations are in the README.

## Phase 7: Deploy and demo
- Add `requirements.txt`, using `opencv-python-headless` for the server.
- Check the installed packages for a duplicate `opencv-python`, which `ultralytics` pulls in and which may need system libraries listed in `packages.txt`.
- Deploy on Streamlit Community Cloud.
- Record 2 minutes: problem (20 s), live demo (80 s), limitations (20 s).

**Watch:** [Deploy a Streamlit app](https://www.youtube.com/watch?v=JL9xOs-G1hI)

**Done when:** the public link works in a private browser window.