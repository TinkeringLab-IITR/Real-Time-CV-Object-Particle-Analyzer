# ParticleLens Studio

Browser dashboard for ParticleLens. This folder currently holds the measurement engine and the local YOLO server. The interface follows in later commits.

`src/lab.js` turns an image into particle measurements in plain JavaScript:

- `smooth` applies a box blur to reduce noise.
- `regions` finds the Otsu threshold and groups connected pixels.
- `watershed` splits touching particles using a distance transform.
- `measure` returns area, equivalent diameter, Crofton perimeter and circularity for each mask.
- `metrics` returns the count, D10, D50 and D90.
- `interval` returns a 95% bootstrap interval for D50.

Run the tests from this folder. They need Node.js and no other packages.

```powershell
node tests/core.mjs
```

## YOLO server

`server.py` lets the dashboard use the trained YOLOv8s-seg model through `src/yolo_inference.py`. It runs only on this computer.

- It starts YOLO only if the weights match the validated checkpoint by SHA-256.
- It uses 640 px input and NMS IoU 0.70, and returns objects with confidence of at least 0.35.
- It accepts PNG images up to 2048 px per side and rejects requests from other websites.
- Each mask is sent as pairs of start position and length, which is much smaller than sending every pixel.

Weights are not stored in this repository. The default location is `Projects/particle-yolo-runs/emps_yolov8s/weights/best.pt` in the user folder. Set `PARTICLELENS_WEIGHTS` to use another path.

From the repository root:

```powershell
python studio/server.py
python -m unittest discover -s studio/tests -v
```
