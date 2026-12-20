"""Advanced analysis window. All inputs and reports stay local."""
import csv
import json
import logging
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from time import perf_counter
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2 as cv
import numpy as np

from dashboard import Dashboard
from reporting import report
from benchmark import scene, run
from vision import analyze, corners, rectify, Tracker, fit_lens, lens_maps

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def read(path):
    image = cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return image


def stamp():
    return datetime.now().strftime("%Y%m%d-%H%M%S-%f")


def export(folder, shapes, preview, metadata):
    folder.mkdir(parents=True, exist_ok=True)
    cv.imencode(".png", preview)[1].tofile(folder/"overlay.png")
    good = [s for s in shapes if not s.reason]
    with (folder/"objects.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow("id long_mm short_mm area_mm2 equivalent_diameter_mm circularity aspect_ratio rejection".split())
        for s in shapes:
            if s.reason:
                writer.writerow([""]*7+[s.reason])
            else:
                writer.writerow([s.uid, *s.sides, s.area, s.diameter, s.circularity, s.sides[0]/s.sides[1], ""])
    metadata.update(accepted=len(good), rejected=len(shapes)-len(good))
    if good:
        diameters = [s.diameter for s in good]
        counts, bins = np.histogram(diameters, bins=8)
        metadata.update(mean_diameter_mm=float(np.mean(diameters)),
                        median_diameter_mm=float(np.median(diameters)),
                        bin_edges_mm=bins.tolist(), counts=counts.tolist())
        plot = np.full((400, 760, 3), 248, np.uint8)
        cv.putText(plot, "Equivalent diameter (mm)  /  count", (30, 40), 0, .75, (50, 40, 30), 2)
        for i, count in enumerate(counts):
            x, y = 35+85*i, 330-int(240*count/max(counts))
            cv.rectangle(plot, (x, y), (x+79, 330), (160, 125, 20), -1)
            cv.putText(plot, str(count), (x+27, y-8), 0, .55, (40, 40, 40))
        for i, value in enumerate(bins):
            cv.putText(plot, f"{value:.2f}", (15+85*i, 356), 0, .48, (40, 40, 40))
        cv.imencode(".png", plot)[1].tofile(folder/"distribution.png")
    (folder/"report.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


class Lab(Dashboard):
    def __init__(self, parent):
        self.top = tk.Toplevel(parent)
        self.top.title("Measurement lab  /  Rectified plane")
        self.top.protocol("WM_DELETE_WINDOW", self.close)
        self.top.transient(parent)
        self.top.grab_set()
        self.config = json.loads((ROOT/"settings.json").read_text(encoding="utf-8-sig"))
        RESULTS.mkdir(exist_ok=True)
        self.log = RESULTS/"events.jsonl"
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.job = self.capture = self.timer = self.maps = self.manual = None
        self.mode = tk.StringVar(value="Balanced")
        self.kind = tk.StringVar(value="Rectangles")
        self.light = tk.BooleanVar()
        self.mask = tk.BooleanVar()
        self.status = tk.StringVar()
        self.info = tk.StringVar(value="Synthetic example   /   Switch to Particles to include the discs.")
        self.times = deque(maxlen=120)
        self.frames = deque(maxlen=120)
        self.selected = None
        self.tracker = Tracker()
        self.source = "synthetic"
        self.raw = scene(demo=True)
        self.valid = False
        self.build()
        self.process()

    def record(self, event, **values):
        with self.log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(time=stamp(), event=event, **values))+"\n")

    def reset(self):
        self.selected = None
        self.fit_views()
        self.tracker = Tracker()
        self.frames.clear()
        self.times.clear()
        self.process()

    def example(self):
        self.stop()
        self.manual = self.maps = None
        self.light.set(False)
        self.mode.set("Balanced")
        self.source, self.raw = "synthetic", scene(demo=True)
        self.info.set("Synthetic example  /  Rectangles finds two. Particles includes three discs.")
        self.reset()

    def open(self):
        self.stop()
        path = filedialog.askopenfilename(parent=self.top, filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")])
        if path:
            try:
                self.raw = read(path)
            except (OSError, ValueError, cv.error) as exc:
                self.info.set(str(exc))
                return
            self.source = Path(path).name
            self.info.set(self.source)
            self.manual = None
            self.reset()

    def mark(self):
        self.stop()
        self.manual = []
        self.reset()

    def click(self, event):
        if self.manual is None or len(self.manual) >= 4:
            self.hit(event)
            return
        x, y = (event.x-self.x)/self.zoom, (event.y-self.y)/self.zoom
        if 0 <= x < self.raw.shape[1] and 0 <= y < self.raw.shape[0]:
            self.manual.append((x, y))
            self.process()

    def process(self):
        start = perf_counter()
        self.valid = False
        image = self.raw
        try:
            if self.maps is not None:
                if self.maps[0].shape[:2] != image.shape[:2]:
                    raise ValueError("Lens resolution mismatch. Clear lens or load matching profile.")
                image = cv.remap(image, *self.maps, cv.INTER_LINEAR)
            if self.manual is not None and len(self.manual) < 4:
                self.preview = image.copy()
                for point in self.manual:
                    cv.circle(self.preview, tuple(map(int, point)), 6, (30, 180, 255), -1)
                self.status.set("200 x 140 mm plane  /  Click "+["top left", "top right", "bottom right", "bottom left"][len(self.manual)])
                self.update_panel()
                return
            if self.manual is None:
                quad, self.residual = corners(image, with_error=True)
            else:
                quad = self.manual
            plane = rectify(image, quad)
            self.shapes, mask = analyze(plane, self.mode.get(), self.kind.get()=="Particles",
                                        self.light.get(), minimum=self.config["minimum_area_px"])
            self.tracker.update(self.shapes)
        except (ValueError, cv.error) as exc:
            self.tracker.update([])
            self.preview = image
            self.status.set(str(exc).splitlines()[0][:105])
            self.update_panel()
            return
        self.valid = True
        self.times.append((perf_counter()-start)*1000)
        self.frames.append(perf_counter())
        self.preview = cv.cvtColor(mask, cv.COLOR_GRAY2BGR) if self.mask.get() else plane
        self.clean = self.preview.copy()
        good = 0
        for s in self.shapes:
            color = (35, 50, 225) if s.reason else (75, 190, 25)
            cv.drawContours(self.preview, [s.contour], -1, color, 2)
            label = s.reason
            if not label:
                good += 1
                value = (f"D {s.diameter:.1f}" if self.kind.get()=="Particles"
                         else f"{s.sides[0]:.1f} x {s.sides[1]:.1f}")
                label = f"#{s.uid} {value} mm"
            x, y, _, _ = cv.boundingRect(s.contour)
            at = (min(590, x), max(18, y-6))
            for ink, thickness in [((255, 255, 255), 3), ((40, 40, 40), 1)]:
                cv.putText(self.preview, label, at, 0, .5, ink, thickness, cv.LINE_AA)
        fps = ""
        if self.capture is not None and len(self.frames) > 1:
            fps = f" | {(len(self.frames)-1)/(self.frames[-1]-self.frames[0]):.1f} live FPS"
        lens = " | lens on" if self.maps is not None else ""
        self.status.set(f"{good} candidates | {len(self.shapes)-good} rejected | "
                        f"{self.times[-1]:.1f} ms | p95 {np.percentile(self.times,95):.1f} ms{fps}{lens}")
        self.update_panel()

    def camera(self):
        self.stop()
        self.capture = cv.VideoCapture(self.config["camera_index"])
        self.manual = None
        self.selected = None
        self.tracker = Tracker()
        self.times.clear()
        self.frames.clear()
        self.tick()

    def tick(self):
        self.timer = None
        ok, image = self.capture.read()
        if not ok:
            self.stop()
            self.info.set("Camera unavailable. Previous frame retained.")
            return
        self.raw, self.source = image, "webcam"
        self.info.set("Live  /  Keep all four markers visible. Freeze to inspect.")
        self.process()
        self.timer = self.top.after(5, self.tick)

    def stop(self):
        if self.timer is not None:
            self.top.after_cancel(self.timer)
            self.timer = None
        if self.capture is not None:
            self.capture.release()
            self.capture = None
            self.stats[2].config(text="N/A")
            self.info.set("Frozen webcam frame")

    def save(self):
        self.stop()
        if not self.valid:
            self.info.set("Calibrate the plane before exporting.")
            return
        folder = RESULTS/stamp()
        metadata = dict(calibration=self.quality.get(), frames=len(self.times),
                    source=self.source, mode=self.mode.get(), kind=self.kind.get(),
                    lens=self.maps is not None, manual=self.manual, light=self.light.get(),
                    p95_ms=float(np.percentile(self.times, 95)))
        export(folder, self.shapes, self.preview, metadata)
        report(folder, self.raw, metadata, self.shapes)
        self.last_report = folder/"report.html"
        self.report_link.pack(side="right")
        self.record("export", report=folder.name, candidates=len(self.shapes))
        self.info.set(f"Saved results/{folder.name}/report.html and data files")

    def fit(self):
        self.stop()
        files = filedialog.askopenfilenames(parent=self.top, title="Select 8+ chessboard views")
        if files:
            self.submit(lambda: fit_lens(read(p) for p in files), self.install_lens)

    def install_lens(self, profile):
        path = RESULTS/("lens-"+stamp()+".npz")
        np.savez(path, **profile)
        self.maps = lens_maps(profile)
        self.manual = None
        self.reset()
        self.record("lens_fit", rms=profile["rms"])
        self.info.set(f"Lens RMS {profile['rms']:.3f} px  /  results/{path.name}")

    def load_lens(self):
        self.stop()
        path = filedialog.askopenfilename(parent=self.top, filetypes=[("Lens", "*.npz")])
        if path:
            try:
                with np.load(path, allow_pickle=False) as profile:
                    if min(profile["size"]) < 1 or max(profile["size"]) > 8192:
                        raise ValueError("Unsupported profile dimensions")
                    self.maps = lens_maps(profile)
                self.manual = None
                self.reset()
            except (KeyError, ValueError, OSError, cv.error) as exc:
                self.info.set(str(exc))

    def clear_lens(self):
        self.maps = self.manual = None
        self.reset()

    def physical(self):
        path = filedialog.askopenfilename(parent=self.top, filetypes=[("Manifest", "*.csv")])
        if path:
            self.benchmark(path)

    def benchmark(self, path, stress=False):
        self.stop()
        folder = RESULTS/(("stress-" if stress else "physical-" if path else "synthetic-")+stamp())
        def done(report):
            self.record("benchmark", report=folder.name, dataset=report["dataset"])
            lines = []
            for key in ("single_scale", "rectified", "balanced"):
                m = report[key]
                error = f"{m['mae_mm']:.3f} mm" if m["accepted"] else "unavailable"
                lines.append(f"{key}   {m['accepted']}/{m['attempts']}   MAE {error}")
            self.info.set(f"Report saved in results/{folder.name}")
            messagebox.showinfo(report["dataset"], "\n".join(lines), parent=self.top)
        self.submit(lambda: run(folder, path, stress), done)

    def submit(self, task, callback):
        if self.job is not None:
            self.info.set("A calculation is already running.")
            return
        self.info.set("Processing in background...")
        self.job = self.pool.submit(task)
        def check():
            if not self.job.done():
                self.top.after(200, check)
                return
            job, self.job = self.job, None
            try:
                callback(job.result())
            except Exception as exc:
                logging.exception("Analysis failed")
                self.info.set(str(exc)[:140])
        check()

    def close(self):
        self.stop()
        self.pool.shutdown(wait=False, cancel_futures=True)
        ttk.Style(self.top).theme_use(self.old_theme)
        self.top.destroy()
