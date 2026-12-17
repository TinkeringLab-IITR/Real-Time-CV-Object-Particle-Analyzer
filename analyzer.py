import csv
import hashlib
import math
from datetime import datetime
from pathlib import Path
from statistics import mean
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

import cv2
import numpy as np

from measurement import detect, errors, scale

ROOT = Path(__file__).resolve().parent
PHOTO = ROOT.parent / "CV-test.jpg"
# Approximate marks read from the supplied portrait photo, in source pixels.
DEMO = [(321, 624), (321, 1442), (426, 628), (538, 628)]


def read_image(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


class Analyzer:
    def __init__(self, root):
        self.root = root
        root.title("IITR  /  Flat object analyzer")
        self.image = None
        self.source = None
        self.points = []
        self.auto = False
        self.light = tk.BooleanVar()
        self.reference = tk.StringVar(value="145")
        self.rows = []
        self.folder = ROOT / "results" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        bar = ttk.Frame(root, padding=6)
        bar.pack(fill="x")
        for label, action in [("Open image", self.open_file), ("Demo", self.demo),
                              ("Reset", self.reset), ("Undo", self.undo),
                              ("Outlines", self.outlines), ("Save PNG", self.save),
                              ("Validate", self.validate)]:
            ttk.Button(bar, text=label, command=action).pack(side="left")
        options = ttk.Frame(root, padding=4)
        options.pack(fill="x")
        ttk.Label(options, text="Reference (mm)").pack(side="left")
        ttk.Entry(options, textvariable=self.reference, width=9).pack(side="left")
        ttk.Checkbutton(options, text="Light objects on dark surface",
                        variable=self.light, command=self.refresh).pack(side="left")
        self.camera = self.timer = None
        self.camera_button = ttk.Button(options, text="Camera", command=self.camera_toggle)
        self.camera_button.pack(side="left")
        root.protocol("WM_DELETE_WINDOW", self.close)
        ttk.Button(options, text="Advanced lab", command=self.lab).pack(side="left")
        self.summary = ttk.Label(options, text="No validation samples")
        self.summary.pack(side="right")
        self.status = ttk.Label(root, padding=6, text="Open a still image to begin.")
        self.status.pack()
        self.canvas = tk.Canvas(root, bg="#142131", highlightthickness=0,
                                width=min(1100, root.winfo_screenwidth()-80),
                                height=min(760, root.winfo_screenheight()-230))
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda event: self.draw())
        self.canvas.bind("<Button-1>", self.click)
        self.reset()
        self.reference.trace_add("write", lambda *_: self.reset())
        if PHOTO.exists():
            self.demo()

    def lab(self):
        from lab import Lab
        self.stop_camera()
        Lab(self.root)

    def camera_toggle(self):
        if self.camera is not None:
            self.stop_camera()
            return
        self.camera = cv2.VideoCapture(0)
        if not self.camera.isOpened():
            self.stop_camera()
            messagebox.showerror("Camera", "Cannot open the default camera.")
            return
        self.camera_button.config(text="Freeze")
        self.image = self.source = None
        self.canvas.delete("all")
        self.status.config(text="Waiting for camera")
        self.reset()
        self.next_frame()

    def next_frame(self):
        self.timer = None
        ok, frame = self.camera.read()
        if not ok or frame is None or not frame.size:
            self.stop_camera()
            self.status.config(text="Camera stopped. No new frame received.")
            messagebox.showerror("Camera", "No frame received. Camera stopped.")
            return
        changed = self.image is None or frame.shape != self.image.shape
        if changed:
            self.set_image(frame, "webcam")
        else:
            self.image = frame
            self.refresh()
        self.timer = self.root.after(30, self.next_frame)

    def stop_camera(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None
        if self.camera is not None:
            self.camera.release()
            self.camera = None
        self.camera_button.config(text="Camera")

    def close(self):
        self.stop_camera()
        self.root.destroy()


    def load(self, path):
        self.stop_camera()
        try:
            image = read_image(path)
            if image is None:
                raise ValueError("Unsupported or damaged image.")
        except (OSError, cv2.error, ValueError) as exc:
            messagebox.showerror("Cannot open photo", str(exc))
            return False
        self.set_image(image, Path(path).name)
        return True

    def set_image(self, image, source="memory"):
        """Start a new measurement with a frame and its provenance together."""
        self.image, self.source = image, source
        self.reset()

    def open_file(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")])
        if path:
            self.load(path)

    def demo(self):
        if self.load(PHOTO) and hashlib.sha256(PHOTO.read_bytes()).hexdigest() == '058b7a22dbe53c97d676e4fe6d0aaca5fd76de7256d98925fd3bd7e3cb51c4b5':
            self.reference.set("145")
            self.points = DEMO.copy()
            self.draw()

    def reset(self):
        self.points = []
        self.auto = False
        self.refresh()

    def undo(self):
        if self.auto:
            self.auto = False
        elif self.points:
            self.points.pop()
        self.refresh()

    def outlines(self):
        if len(self.points) < 2:
            messagebox.showinfo("Calibration", "Click both reference endpoints first.")
            return
        self.points = self.points[:2]
        self.auto = not self.auto
        self.refresh()

    def refresh(self):
        self.selected = None
        self.estimate = self.factor = None
        self.view = self.zoom = None
        self.boxes = []
        self.ms = None
        if self.auto:
            self.boxes, self.ms = detect(self.image, self.light.get())
        self.draw()

    def click(self, event):
        if self.image is None or self.zoom is None:
            return
        x = round((event.x-self.left) / self.zoom)
        y = round((event.y-self.top) / self.zoom)
        h, w = self.image.shape[:2]
        if not (0 <= x < w and 0 <= y < h):
            return
        if self.camera is not None and len(self.points) >= 2:
            self.stop_camera()
        if self.auto:
            hits = [i for i, (box, dims, _) in enumerate(self.boxes)
                    if dims and cv2.pointPolygonTest(box, (x, y), False) >= 0]
            self.selected = hits[0] if len(hits) == 1 else None
            self.estimate = None
        else:
            if len(self.points) == 4:
                self.points = self.points[:2]
            self.points.append((x, y))
            try:
                if len(self.points) == 2:
                    scale(*self.points, float(self.reference.get()))
                if len(self.points) == 4 and math.dist(*self.points[2:]) < 2:
                    raise ValueError("Choose distinct edge endpoints.")
            except ValueError as exc:
                self.points.pop()
                messagebox.showwarning("Check marks", str(exc))
        self.draw()

    def draw(self):
        if self.image is None:
            return
        h, w = self.image.shape[:2]
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        if min(cw, ch) < 5:
            return
        self.zoom = min(cw/w, ch/h)
        size = (max(1, round(w*self.zoom)), max(1, round(h*self.zoom)))
        self.left, self.top = (cw-size[0])//2, (ch-size[1])//2
        view = cv2.resize(self.image, size, interpolation=cv2.INTER_AREA)
        green, yellow, red = (80, 255, 125), (0, 220, 255), (60, 70, 255)

        def pos(point):
            return tuple(round(float(v)*self.zoom) for v in point)

        def label(point, text, color):
            x, y = pos(point)
            x = max(2, min(x, size[0]-10*len(text)))
            y = max(17, min(y-7, size[1]-6))
            for ink, thickness in [((0, 0, 0), 3), (color, 1)]:
                cv2.putText(view, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                            0.46, ink, thickness, cv2.LINE_AA)

        n = len(self.points)
        instructions = ["Click reference start", "Click reference end",
                        "Click object edge start", "Click object edge end",
                        "Click another edge to measure again"]
        status = instructions[n]
        for i, point in enumerate(self.points):
            color = yellow if i < 2 else green
            cv2.circle(view, pos(point), 3, color, -1)
            if i % 2:
                cv2.line(view, pos(self.points[i-1]), pos(point), color, 2)
        if n >= 2:
            self.factor = scale(*self.points[:2], float(self.reference.get()))
            label(self.points[0], self.reference.get()+" mm", yellow)
            if n == 4:
                length = math.dist(*self.points[2:]) * self.factor
                label(self.points[2], f"{length:.2f} mm", green)
                status = f"Estimate {length:.2f} mm  |  " + status
            status += f"  |  {self.factor:.5f} mm/px"
        if self.auto:
            count = sum(dims is not None for _, dims, _ in self.boxes)
            status = f"{count} candidates  |  {self.ms:.1f} ms  |  Click a verified outline or use manual mode"
            for i, (box, dims, reason) in enumerate(self.boxes):
                selected = self.selected == i
                color = green if selected else yellow if dims else red
                cv2.polylines(view, [np.array([pos(p) for p in box], np.int32)], True, color, 2)
                if selected:
                    self.estimate = [v*self.factor for v in dims]
                    reason = "%.2f x %.2f mm" % tuple(self.estimate)
                    status = f"Estimate {reason}  |  Detection {self.ms:.1f} ms"
                if reason:
                    label(box.min(axis=0), reason, color)
        if self.camera is not None and n >= 2:
            status = "Live | Click to freeze and measure | " + status
        self.status.config(text=status)
        self.view = view
        self.preview = tk.PhotoImage(data=cv2.imencode(".png", view)[1].tobytes(), format="png")
        self.canvas.delete("all")
        self.canvas.create_image(self.left, self.top, anchor="nw", image=self.preview)

    def save(self):
        if self.view is not None:
            self.stop_camera()
            self.folder.mkdir(parents=True, exist_ok=True)
            path = self.folder / datetime.now().strftime("%H%M%S-%f.png")
            cv2.imencode(".png", self.view)[1].tofile(path)
            messagebox.showinfo("Saved preview", str(path))

    def validate(self):
        if not self.auto or self.selected is None or self.estimate is None:
            messagebox.showinfo("Validation", "Select a verified rectangular outline first.")
            return
        name = simpledialog.askstring("Sample", "Object name and orientation")
        if not name or not name.strip():
            return
        actual = []
        for side in ("long", "short"):
            value = simpledialog.askfloat("Independent measurement", f"Measured {side} side (mm)")
            if value is None:
                return
            actual.append(value)
        try:
            delta = errors(self.estimate, actual)
        except ValueError as exc:
            messagebox.showerror("Invalid measurement", str(exc))
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        row = [self.source or "memory", name, self.factor, *self.estimate, *sorted(actual, reverse=True),
               *reversed(delta), self.ms]
        with (self.folder / "validation.csv").open("a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            if not self.rows:
                writer.writerow("source sample mm_per_px est_long est_short true_long true_short err_long err_short detection_ms".split())
            writer.writerow(row)
        self.rows.append(row)
        mae = mean(v for r in self.rows for v in r[-3:-1])
        timing = mean(r[-1] for r in self.rows)
        self.summary.config(text=f"{len(self.rows)} samples | MAE {mae:.2f} mm | Mean {timing:.1f} ms")


if __name__ == "__main__":
    window = tk.Tk()
    app = Analyzer(window)
    window.after(500, lambda: print("Interface ready.", app.status.cget("text")))
    window.mainloop()
    print("Window closed normally.")
