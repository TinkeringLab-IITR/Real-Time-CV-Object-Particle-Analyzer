"""The whole analysis in one call.

    from psa.pipeline import analyze_image
    res = analyze_image("data/samples/synthetic_circles.png")
    res.df          # one row per particle (pandas DataFrame)
    res.overlay     # RGB image with outlines and ids
    res.mask        # the cleaned binary mask

Steps: load -> preprocess (Stage 2) -> threshold (Stage 3) -> refine
(Stage 4) -> find_particles + basic_measurements (Stage 5).

Every setting lives in one plain dict (see :data:`DEFAULT_CONFIG`), so a
result can always be reproduced: save the config next to the CSV.

Design note: the result is a ``NamedTuple``. Use the names (``res.df``,
``res.mask``), not tuple unpacking: later stages add fields (calibration,
summary statistics), and code that uses names keeps working.
"""

from __future__ import annotations

import copy
from os import PathLike
from typing import Any, Mapping, NamedTuple

import numpy as np
import pandas as pd

from . import preprocess as _pre
from .io import load_image
from .measure import basic_measurements, find_particles
from .segment import REFINE_DEFAULTS, guess_invert, refine_mask, threshold
from .visualize import draw_overlay

__all__ = ["DEFAULT_CONFIG", "AnalysisResult", "make_config", "analyze_image"]

DEFAULT_CONFIG: dict[str, Any] = {
    # "bright" particles on a dark background, "dark" on a light one, or
    # "auto" (guess from the image: the background covers more than half).
    # This single switch sets both the background-correction polarity and
    # the threshold's invert flag, so the two can never disagree.
    "polarity": "bright",
    "preprocess": {
        "gray": True,
        "denoise": {"method": "median", "ksize": 5},
        "background": {"method": "opening", "kernel_size": 101, "mode": "subtract"},
        "contrast": None,  # CLAHE is off by default: it amplifies noise and shifts edges
    },
    "threshold": {"method": "otsu"},  # plus that method's parameters, e.g. {"method": "adaptive", "block_size": 101}
    "refine": dict(REFINE_DEFAULTS),
    "particles": {"min_area_px": 20, "max_area_px": None, "connectivity": 8},
}

_SECTIONS = ("polarity", "preprocess", "threshold", "refine", "particles")


class AnalysisResult(NamedTuple):
    """Everything :func:`analyze_image` produces. Use the field names."""

    df: pd.DataFrame            # one row per particle
    overlay: np.ndarray         # RGB uint8: image with outlines and ids
    mask: np.ndarray            # uint8 0/255: the cleaned mask
    labels: np.ndarray          # int32 label image, 0 = background, i = row with id i
    contours: list              # contours[i] = outline of particle id i + 1
    threshold: float | None     # the global threshold T (None for adaptive)
    config: dict                # the full config actually used (defaults filled in)


def make_config(config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return a complete config: :data:`DEFAULT_CONFIG` updated with ``config``.

    Merging is one level deep: ``{"refine": {"open_ksize": 5}}`` changes only
    that key of ``refine``. Inside ``preprocess`` a step's dict is replaced
    whole, and ``None`` switches a step off, e.g.
    ``{"preprocess": {"background": None}}``. Unknown keys raise an error
    with the list of valid ones (typos should not be silently ignored).
    """
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if config is None:
        return cfg
    if not isinstance(config, Mapping):
        raise TypeError(f"config must be a dict, got {type(config).__name__}.")
    unknown = [k for k in config if k not in _SECTIONS]
    if unknown:
        raise KeyError(f"Unknown config section(s) {unknown}. Valid sections: {list(_SECTIONS)}.")
    for key, value in config.items():
        if key == "polarity":
            cfg[key] = value
            continue
        if value is None:
            raise ValueError(f"config['{key}'] cannot be None; give a dict (or leave the key out for defaults).")
        if not isinstance(value, Mapping):
            raise TypeError(f"config['{key}'] must be a dict, got {type(value).__name__}.")
        if key == "threshold" and "method" in value and value["method"] != cfg["threshold"]["method"]:
            cfg["threshold"] = {}  # a new method: drop the old method's parameters
        if key in ("refine", "particles"):
            bad = [k for k in value if k not in cfg[key]]
            if bad:
                raise KeyError(f"Unknown key(s) {bad} in config['{key}']. Valid keys: {list(cfg[key])}.")
        cfg[key].update(copy.deepcopy(dict(value)))
    if cfg["polarity"] not in ("bright", "dark", "auto"):
        raise ValueError(f"polarity must be 'bright', 'dark' or 'auto', got {cfg['polarity']!r}.")
    if "invert" in cfg["threshold"]:
        raise KeyError("Set config['polarity'] = 'dark' instead of threshold['invert']; "
                       "polarity also fixes the background-correction step.")
    return cfg


def analyze_image(image: str | PathLike | np.ndarray, config: Mapping[str, Any] | None = None) -> AnalysisResult:
    """Run the full pipeline on one image (a file path or an array).

    Arrays are used as they are (grey, or BGR colour as OpenCV loads it).
    Returns an :class:`AnalysisResult`; ``res.df`` is empty (with all its
    columns) when no particle is found.
    """
    cfg = make_config(config)
    img = load_image(image) if isinstance(image, (str, PathLike)) else image
    if not isinstance(img, np.ndarray):
        raise TypeError(f"image must be a file path or a NumPy array, got {type(image).__name__}.")

    polarity = cfg["polarity"]
    if polarity == "auto":
        polarity = "dark" if guess_invert(_pre.to_gray(img)) else "bright"
        cfg["polarity"] = polarity

    pre_cfg = copy.deepcopy(cfg["preprocess"])
    if pre_cfg.get("background"):
        bg = {**pre_cfg["background"], "particles": polarity}
        # a background kernel larger than the image is meaningless; shrink it
        # to the largest odd size that fits and record that in the config
        fit = min(img.shape[:2]) - (1 - min(img.shape[:2]) % 2)
        if bg.get("kernel_size", 101) > fit:
            bg["kernel_size"] = fit
            cfg["preprocess"]["background"]["kernel_size"] = fit
        pre_cfg["background"] = bg
    gray = _pre.preprocess(img, pre_cfg)
    if gray.ndim == 3:  # the user switched "gray" off on a colour image
        gray = _pre.to_gray(gray)

    th = dict(cfg["threshold"])
    method = th.pop("method", "otsu")
    mask, t = threshold(gray, method, invert=(polarity == "dark"), **th)
    mask = refine_mask(mask, **cfg["refine"])
    contours, labels = find_particles(mask, **cfg["particles"])
    df = basic_measurements(contours, labels)
    overlay = draw_overlay(img, contours)
    return AnalysisResult(df, overlay, mask, labels, contours, t, cfg)
