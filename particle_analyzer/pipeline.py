"""The whole analysis in one call: image in -> label image + measurement table + overlay out."""
from dataclasses import dataclass, replace
from typing import Optional

import cv2
import numpy as np
import pandas as pd

from .config import Config
from .measure import measure_labels
from .overlay import draw_overlay
from .segmentation import segment


@dataclass
class AnalysisResult:
    labels: np.ndarray
    table: pd.DataFrame
    contours: list
    overlay: np.ndarray          # BGR picture with the particles drawn on it
    n_blobs: int                 # connected blobs before splitting (= what plain contours would count)
    n_split: Optional[int]       # extra particles created by splitting touching blobs
    scale: float                 # factor the image was shrunk by (1.0 = not shrunk)
    cfg: Config                  # the settings actually used (um_per_px adjusted if shrunk)


def analyze(img: np.ndarray, cfg: Config = Config(), show_ids: bool = True) -> AnalysisResult:
    # Very large images are shrunk for speed; each pixel then covers more real distance, so um_per_px grows.
    scale = 1.0
    longest = max(img.shape[:2])
    if cfg.max_side and longest > cfg.max_side:
        scale = cfg.max_side / longest
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cfg = replace(cfg, um_per_px=cfg.um_per_px / scale)

    labels, n_blobs = segment(img, cfg)
    table, contours = measure_labels(labels, cfg)
    overlay = draw_overlay(img, table, contours, show_ids=show_ids)
    n_split = (len(table) - n_blobs) if len(table) else None
    return AnalysisResult(labels, table, contours, overlay, n_blobs, n_split, scale, cfg)