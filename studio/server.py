import hashlib
import json
import os
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
INDEX = ROOT / "ParticleLens-Studio.html"
WEIGHTS = Path(os.environ.get("PARTICLELENS_WEIGHTS") or Path.home() / "Projects" / "particle-yolo-runs" / "emps_yolov8s" / "weights" / "best.pt")
EXPECTED = "a9c9760ade7bb4c56e2ed6928b01244b1d4b8ab8a1e97cac1a7225a7e8e9047f"
LOCK = threading.Lock()
MODEL = None


def check_weights():
    return WEIGHTS.is_file() and hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() == EXPECTED


def encode(mask):
    import numpy as np
    m = np.asarray(mask, dtype=bool).ravel()
    idx = np.flatnonzero(np.diff(m, prepend=False, append=False))
    idx[1::2] -= idx[::2]
    return idx.tolist()


def run(data):
    import numpy as np
    import cv2
    import torch
    from ultralytics import YOLO
    global MODEL
    if len(data) < 24 or data[:8] != b'\x89PNG\r\n\x1a\n' or max(int.from_bytes(data[i:i+4], "big") for i in (16,20)) > 2048:
        raise ValueError("Expected a PNG up to 2048 pixels per side")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Invalid image")
    if MODEL is None:
        if not check_weights():
            raise ValueError("Expected the validated EMPS checkpoint")
        MODEL = YOLO(str(WEIGHTS))
    from src.yolo_inference import predict_instances
    result = predict_instances(MODEL, image, imgsz=640, conf=0.05, iou=0.70,
                               max_det=600, device="0" if torch.cuda.is_available() else "cpu")
    objects = []
    for instance, confidence in zip(result.instances, result.scores):
        if confidence >= 0.35:
            objects.append(dict(runs=encode(instance.to_full_mask(image.shape)), confidence=confidence))
    return objects


class Handler(BaseHTTPRequestHandler):
    def respond(self, obj, status=200):
        html = isinstance(obj, bytes)
        body = obj if html else json.dumps(obj, separators=(',', ':')).encode()
        self.send_response(status)
        self.send_header("Content-Type", ("text/html" if html else "application/json") + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.headers.get("Host") != self.server.address:
            return self.respond({}, 403)
        if self.path == "/":
            page = INDEX.read_bytes() if INDEX.is_file() else b"<p>The server is running. The dashboard page is not built yet.</p>"
            return self.respond(page)
        if self.path == "/api/status":
            return self.respond(dict(ready=self.server.ready))
        self.respond({}, 404)

    def do_POST(self):
        if (self.path != "/api/predict" or self.headers.get("Host") != self.server.address
                or self.headers.get("Origin") != "http://" + self.server.address
                or self.headers.get("X-ParticleLens") != "studio"
                or self.headers.get("Content-Type") != "image/png"):
            return self.respond({}, 403)
        if not self.server.ready:
            return self.respond(dict(error="Validated weights unavailable."), 503)
        size = self.headers.get("Content-Length", "")
        if not size.isdigit() or not 0 < int(size) <= 20000000:
            return self.respond(dict(error="Invalid image size."), 413)
        try:
            data = self.rfile.read(int(size))
            with LOCK:
                objects = run(data)
            self.respond(dict(objects=objects))
        except Exception as exc:
            print("Prediction error:", exc, flush=True)
            self.respond(dict(error="Prediction failed. Check the Python console and the YOLO environment."), 500)


def serve():
    import importlib.util
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.address = "127.0.0.1:" + str(server.server_port)
    server.ready = check_weights() and all(importlib.util.find_spec(m) for m in ["cv2", "torch", "ultralytics", "numpy"])
    url = "http://" + server.address + "/"
    print("ParticleLens Studio", url, flush=True)
    print("YOLO checkpoint verified." if server.ready else f"Browser methods available. Check Python and {WEIGHTS}.", flush=True)
    print("Keep this window open. Ctrl+C stops the server.", flush=True)
    if not os.environ.get('PARTICLELENS_NO_OPEN'):
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    serve()
