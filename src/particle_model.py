"""Single-image and video-frame inference. Inputs use OpenCV's BGR convention."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Particle:
    """A mask cropped to its extent, with its origin in original-image pixels."""

    x: int
    y: int
    mask: np.ndarray
    confidence: float

    @property
    def region(self):
        h, w = self.mask.shape
        return np.s_[self.y:self.y + h, self.x:self.x + w]

    def measurement(self, shape):
        h, w = self.mask.shape
        points = cv2.findNonZero(self.mask)
        area = len(points)
        length, width = sorted(cv2.minAreaRect(points)[1], reverse=True)
        return {
            "confidence": self.confidence,
            "area_px2": area,
            "diameter_px": np.sqrt(4 * area / np.pi),
            "length_px": length,
            "width_px": width,
            "aspect_ratio": length / width if width else np.nan,
            "touches_border": (self.x == 0 or self.y == 0 or
                               self.x + w == shape[1] or self.y + h == shape[0]),
        }


@dataclass
class FrameResult:
    shape: tuple[int, int]
    particles: list[Particle]

    def table(self):
        columns = ["particle_id", "confidence", "area_px2", "diameter_px",
                   "length_px", "width_px", "aspect_ratio", "touches_border"]
        return pd.DataFrame(
            [dict(particle_id=i, **obj.measurement(self.shape))
             for i, obj in enumerate(self.particles, 1)], columns=columns
        )

    def overlay(self, frame, show_ids=False):
        image = as_bgr(frame).copy()
        if image.shape[:2] != self.shape:
            raise ValueError("Expected a frame of the original dimensions")
        for i, obj in enumerate(self.particles, 1):
            contours, _ = cv2.findContours(obj.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            color = (40 + i * 71 % 210, 235, 20 + i * 43 % 210)
            cv2.drawContours(image, contours, -1, color, 1, offset=(obj.x, obj.y))
            if show_ids:
                cv2.putText(image, str(i), (obj.x, max(12, obj.y)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.4, (0, 165, 255), 1, cv2.LINE_AA)
        return image


def as_bgr(frame):
    if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or not frame.size:
        raise ValueError("Supply a nonempty uint8 image")
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Expected grayscale or three-channel BGR")
    return np.ascontiguousarray(frame)


def unpack(result, shape):
    if result.masks is None:
        if len(result.boxes):
            raise ValueError("Detections have no masks")
        return FrameResult(shape, [])
    if tuple(result.masks.shape) != (len(result.boxes), *shape):
        raise ValueError("Expected one original-resolution mask per detection")
    particles = []
    # Use individual crops so two overlapping masks never overwrite one another.
    for (bounds, tensor), score in zip(result.masks.crops(), result.boxes.conf.tolist(), strict=True):
        x, y, _, _ = bounds
        mask = tensor.byte().cpu().numpy()
        dx, dy, w, h = cv2.boundingRect(mask)
        if w and h:
            particles.append(Particle(int(x + dx), int(y + dy),
                                      mask[dy:dy + h, dx:dx + w].copy(), float(score)))
    return FrameResult(shape, particles)


class ParticleModel:
    """Load once and call analyze for every image or frame. IDs reset each frame."""

    def __init__(self, weights, device=None):
        import torch
        from ultralytics import YOLO

        path = Path(weights)
        if not path.is_file():
            raise FileNotFoundError(f"Missing trained particle checkpoint {path}")
        self.model = YOLO(str(path))
        if self.model.task != "segment" or self.model.names != {0: "particle"}:
            raise ValueError("Use the one-class particle segmentation checkpoint from Module 8")
        self.device = device if device is not None else (0 if torch.cuda.is_available() else "cpu")

    def analyze(self, frame, *, conf=0.25, iou=0.70, imgsz=640, max_det=600):
        image = as_bgr(frame)
        result = self.model.predict(
            image, conf=conf, iou=iou, imgsz=imgsz, max_det=max_det, device=self.device,
            retina_masks=True, save=False, verbose=False,
        )[0]
        return unpack(result, image.shape[:2])

    def video_frames(self, path, stride=1, **settings):
        """Yield zero-based frame index, original BGR frame and frame-local results."""
        if not isinstance(stride, int) or stride < 1:
            raise ValueError("stride must be a positive integer")
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                raise OSError(f"Cannot open video {path}")
            index = 0
            while capture.grab():
                if index % stride == 0:
                    ok, frame = capture.retrieve()
                    if not ok:
                        raise OSError(f"Cannot decode frame {index}")
                    yield index, frame, self.analyze(frame, **settings)
                index += 1
            if index == 0:
                raise OSError("No frames in video")
        finally:
            capture.release()
