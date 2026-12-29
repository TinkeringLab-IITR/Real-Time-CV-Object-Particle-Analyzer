"""Video support: read frames from a file or a camera."""
import cv2
import numpy as np
import pandas as pd

from .config import Config
from .pipeline import analyze


def frame_stream(source):
    """Yield frames one by one from a video path or a camera number."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise IOError(f"Could not open video source {source!r}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()                      # always free the camera / file


def sample_frames(path: str, n: int = 12):
    """n evenly spaced frames from a video file, as (frame_number, frame) pairs."""
    cap = cv2.VideoCapture(path)
    frames = []
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total > 0:
            for i in np.unique(np.linspace(0, total - 1, min(n, total)).astype(int)):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
                ok, frame = cap.read()
                if ok:
                    frames.append((int(i), frame))
    finally:
        cap.release()
    if not frames:
        raise IOError("Could not read any frames from this video")
    return frames


def analyze_video(path: str, cfg: Config, n_frames: int = 12):
    """Analyse sampled frames. Returns ([(frame_number, result)], one table with all particles)."""
    results, tables = [], []
    for number, frame in sample_frames(path, n_frames):
        result = analyze(frame, cfg)
        results.append((number, result))
        if len(result.table):
            table = result.table.copy()
            table.insert(0, "frame", number)
            tables.append(table)
    combined = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    return results, combined