"""Modular computer vision pipeline for particle segmentation and size analysis.

Supports three interchangeable segmentation backends:
1. YOLOv8-seg (fine-tuned instance segmentation model)
2. OpenCV Threshold + Contours (fast baseline for high-contrast images)
3. OpenCV Watershed (classical separation for touching/overlapping objects)

All functions expect OpenCV BGR images (`np.ndarray` of shape H x W x 3, uint8)
and return annotated BGR overlays alongside structured pandas DataFrames.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import pandas as pd

MethodName = Literal["yolo", "contours", "watershed"]

RESULT_COLUMNS = [
    "id",
    "confidence",
    "area_px",
    "area_um2",
    "perimeter_um",
    "diameter_um",
    "aspect_ratio",
    "circularity",
    "bbox_w_px",
    "bbox_h_px",
]

# Visually distinct BGR palette for instance overlays
_PALETTE_BGR = [
    (66, 200, 110),
    (255, 165, 50),
    (80, 120, 255),
    (220, 100, 220),
    (40, 210, 230),
    (120, 230, 80),
    (255, 110, 150),
    (90, 185, 255),
]


def resolve_weights_path(weights_path: str | Path = "weights/best.pt") -> Path | None:
    """Resolve model weights relative to the working directory or this module."""
    candidate = Path(weights_path)
    if candidate.exists():
        return candidate

    module_relative = Path(__file__).resolve().parent / candidate
    if module_relative.exists():
        return module_relative

    # Fallback for older Colab-style paths starting with "content/"
    text = str(weights_path).replace("\\", "/")
    if text.startswith("content/"):
        alt = Path(text.removeprefix("content/"))
        if alt.exists():
            return alt

    return None


def load_model(weights_path: str | Path = "weights/best.pt"):
    """Load a YOLOv8 segmentation model from disk."""
    from ultralytics import YOLO

    resolved = resolve_weights_path(weights_path)
    if resolved is None:
        raise FileNotFoundError(
            f"Model weights not found at '{weights_path}'. "
            "Place your trained file at 'weights/best.pt' or pass a valid path."
        )
    return YOLO(str(resolved))


def _empty_results_df() -> pd.DataFrame:
    return pd.DataFrame(columns=RESULT_COLUMNS)


def _measure_contour(
    cnt: np.ndarray,
    particle_id: int,
    confidence: float,
    scale: float,
) -> dict:
    """Compute physical and geometric shape metrics for a single contour."""
    area_px = float(cv2.contourArea(cnt))
    perimeter_px = float(cv2.arcLength(cnt, closed=True))
    _, _, w, h = cv2.boundingRect(cnt)

    # Equivalent circular diameter: diameter of a circle with the same area
    diameter_px = 2.0 * np.sqrt(area_px / np.pi)

    # Rotation-invariant aspect ratio using the minimum-area bounding rectangle
    (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
    short_side = min(rw, rh)
    long_side = max(rw, rh)
    aspect_ratio = (long_side / short_side) if short_side > 1e-6 else 1.0

    # Circularity = 4 * pi * Area / Perimeter^2 (1.0 for a perfect circle)
    circularity = (
        (4.0 * np.pi * area_px) / (perimeter_px**2) if perimeter_px > 1e-6 else 0.0
    )
    circularity = float(min(max(circularity, 0.0), 1.0))

    return {
        "id": particle_id,
        "confidence": round(float(confidence), 3),
        "area_px": round(area_px, 2),
        "area_um2": round(area_px * (scale**2), 2),
        "perimeter_um": round(perimeter_px * scale, 2),
        "diameter_um": round(diameter_px * scale, 2),
        "aspect_ratio": round(aspect_ratio, 2),
        "circularity": round(circularity, 3),
        "bbox_w_px": int(w),
        "bbox_h_px": int(h),
    }


def _draw_instances(
    image_bgr: np.ndarray,
    contours_and_ids: list[tuple[np.ndarray, int]],
    fill_masks: bool = True,
    fill_alpha: float = 0.28,
    show_labels: bool = True,
) -> np.ndarray:
    """Render semi-transparent masks, contour outlines, and optional ID labels."""
    overlay = image_bgr.copy()
    if fill_masks and contours_and_ids:
        mask_layer = image_bgr.copy()
        for cnt, pid in contours_and_ids:
            color = _PALETTE_BGR[(pid - 1) % len(_PALETTE_BGR)]
            cv2.drawContours(mask_layer, [cnt], -1, color, thickness=cv2.FILLED)
        overlay = cv2.addWeighted(mask_layer, fill_alpha, overlay, 1.0 - fill_alpha, 0.0)

    h_img, w_img = image_bgr.shape[:2]
    font_scale = max(0.35, min(w_img, h_img) / 1400.0)
    line_thickness = max(1, int(round(min(w_img, h_img) / 500.0)))

    for cnt, pid in contours_and_ids:
        color = _PALETTE_BGR[(pid - 1) % len(_PALETTE_BGR)]
        cv2.drawContours(overlay, [cnt], -1, color, thickness=line_thickness)
        if show_labels:
            x, y, _, _ = cv2.boundingRect(cnt)
            label = f"#{pid}"
            text_org = (x, max(12, y - 3))
            cv2.putText(
                overlay,
                label,
                text_org,
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (0, 0, 0),
                thickness=line_thickness + 2,
                lineType=cv2.LINE_AA,
            )
            cv2.putText(
                overlay,
                label,
                text_org,
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                thickness=max(1, line_thickness),
                lineType=cv2.LINE_AA,
            )

    return overlay


def analyze_frame_yolo(
    model,
    image_bgr: np.ndarray,
    microns_per_px: float = 0.5,
    conf: float = 0.25,
    iou: float = 0.7,
    min_area_px: float = 25.0,
    max_det: int = 1000,
    imgsz: int = 640,
    fill_masks: bool = True,
    show_labels: bool = False,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Segment particles using a YOLOv8-seg model (expects BGR input)."""
    scale = max(float(microns_per_px), 1e-9)
    results = model.predict(
        source=image_bgr,
        conf=float(conf),
        iou=float(iou),
        max_det=int(max_det),
        imgsz=int(imgsz),
        retina_masks=True,
        verbose=False,
    )

    rows: list[dict] = []
    drawn: list[tuple[np.ndarray, int]] = []
    pid = 0

    for res in results:
        if res.masks is None:
            continue
        boxes = res.boxes
        for idx, poly in enumerate(res.masks.xy):
            if len(poly) < 3:
                continue
            cnt = poly.astype(np.int32).reshape((-1, 1, 2))
            if cv2.contourArea(cnt) < min_area_px:
                continue

            pid += 1
            score = float(boxes.conf[idx].item()) if boxes is not None else float(conf)
            rows.append(_measure_contour(cnt, pid, score, scale))
            drawn.append((cnt, pid))

    overlay = _draw_instances(
        image_bgr, drawn, fill_masks=fill_masks, show_labels=show_labels
    )
    df = pd.DataFrame(rows, columns=RESULT_COLUMNS) if rows else _empty_results_df()
    return df, overlay


def _preprocess_binary(
    image_bgr: np.ndarray,
    use_otsu: bool = True,
    manual_thresh: int = 127,
    invert: bool = False,
    morph_kernel: int = 3,
    morph_iterations: int = 2,
) -> np.ndarray:
    """Convert BGR frame to a cleaned binary foreground mask."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    thresh_type = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    if use_otsu:
        _, binary = cv2.threshold(
            blurred, 0, 255, thresh_type + cv2.THRESH_OTSU
        )
    else:
        _, binary = cv2.threshold(
            blurred, int(manual_thresh), 255, thresh_type
        )

    k = max(1, int(morph_kernel))
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    iters = max(0, int(morph_iterations))
    if iters > 0:
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=iters)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=iters)

    return binary


def analyze_frame_contours(
    image_bgr: np.ndarray,
    microns_per_px: float = 0.5,
    min_area_px: float = 25.0,
    max_area_frac: float = 0.5,
    use_otsu: bool = True,
    manual_thresh: int = 127,
    invert: bool = False,
    morph_kernel: int = 3,
    morph_iterations: int = 2,
    fill_masks: bool = True,
    show_labels: bool = False,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Segment separated particles using OpenCV thresholding and findContours."""
    scale = max(float(microns_per_px), 1e-9)
    h_img, w_img = image_bgr.shape[:2]
    max_area_px = float(h_img * w_img) * float(max_area_frac)

    binary = _preprocess_binary(
        image_bgr,
        use_otsu=use_otsu,
        manual_thresh=manual_thresh,
        invert=invert,
        morph_kernel=morph_kernel,
        morph_iterations=morph_iterations,
    )
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    rows: list[dict] = []
    drawn: list[tuple[np.ndarray, int]] = []
    pid = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area_px or area > max_area_px:
            continue
        pid += 1
        rows.append(_measure_contour(cnt, pid, 1.0, scale))
        drawn.append((cnt, pid))

    overlay = _draw_instances(
        image_bgr, drawn, fill_masks=fill_masks, show_labels=show_labels
    )
    df = pd.DataFrame(rows, columns=RESULT_COLUMNS) if rows else _empty_results_df()
    return df, overlay


def analyze_frame_watershed(
    image_bgr: np.ndarray,
    microns_per_px: float = 0.5,
    min_area_px: float = 25.0,
    max_area_frac: float = 0.5,
    use_otsu: bool = True,
    manual_thresh: int = 127,
    invert: bool = False,
    morph_kernel: int = 3,
    morph_iterations: int = 2,
    dist_ratio: float = 0.4,
    fill_masks: bool = True,
    show_labels: bool = False,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Separate touching particles using OpenCV distance transform + Watershed."""
    scale = max(float(microns_per_px), 1e-9)
    h_img, w_img = image_bgr.shape[:2]
    max_area_px = float(h_img * w_img) * float(max_area_frac)

    binary = _preprocess_binary(
        image_bgr,
        use_otsu=use_otsu,
        manual_thresh=manual_thresh,
        invert=invert,
        morph_kernel=morph_kernel,
        morph_iterations=morph_iterations,
    )

    k = max(3, int(morph_kernel))
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    sure_bg = cv2.dilate(binary, kernel, iterations=3)
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    max_dist = float(dist.max()) if dist.size > 0 else 0.0
    if max_dist <= 0.0:
        return _empty_results_df(), image_bgr.copy()

    _, sure_fg = cv2.threshold(dist, float(dist_ratio) * max_dist, 255, cv2.THRESH_BINARY)
    sure_fg = sure_fg.astype(np.uint8)
    unknown = cv2.subtract(sure_bg, sure_fg)

    num_labels, markers = cv2.connectedComponents(sure_fg)
    if num_labels <= 1:
        return _empty_results_df(), image_bgr.copy()

    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(image_bgr.copy(), markers)

    rows: list[dict] = []
    drawn: list[tuple[np.ndarray, int]] = []
    pid = 0

    for label in np.unique(markers):
        # 1 is background, -1 is watershed boundary line
        if label <= 1:
            continue
        inst_mask = np.zeros((h_img, w_img), dtype=np.uint8)
        inst_mask[markers == label] = 255
        contours, _ = cv2.findContours(
            inst_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            continue
        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        if area < min_area_px or area > max_area_px:
            continue
        pid += 1
        rows.append(_measure_contour(cnt, pid, 1.0, scale))
        drawn.append((cnt, pid))

    overlay = _draw_instances(
        image_bgr, drawn, fill_masks=fill_masks, show_labels=show_labels
    )
    df = pd.DataFrame(rows, columns=RESULT_COLUMNS) if rows else _empty_results_df()
    return df, overlay


def analyze_frame(
    image_bgr: np.ndarray,
    method: MethodName = "yolo",
    model=None,
    microns_per_px: float = 0.5,
    **kwargs,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Unified entry point to analyze a single BGR image with the chosen method."""
    if method == "yolo":
        if model is None:
            raise ValueError("A loaded YOLO model must be provided when method='yolo'.")
        return analyze_frame_yolo(
            model=model,
            image_bgr=image_bgr,
            microns_per_px=microns_per_px,
            **kwargs,
        )
    if method == "contours":
        return analyze_frame_contours(
            image_bgr=image_bgr,
            microns_per_px=microns_per_px,
            **kwargs,
        )
    if method == "watershed":
        return analyze_frame_watershed(
            image_bgr=image_bgr,
            microns_per_px=microns_per_px,
            **kwargs,
        )
    raise ValueError(f"Unsupported segmentation method: {method!r}")


def compute_psd_stats(df: pd.DataFrame) -> dict[str, float]:
    """Compute standard particle size distribution summary metrics (D10/D50/D90/Span)."""
    if df.empty:
        return {
            "count": 0,
            "mean_um": 0.0,
            "std_um": 0.0,
            "min_um": 0.0,
            "max_um": 0.0,
            "d10_um": 0.0,
            "d50_um": 0.0,
            "d90_um": 0.0,
            "span": 0.0,
            "mean_aspect_ratio": 0.0,
            "mean_circularity": 0.0,
        }

    diam = df["diameter_um"].dropna().to_numpy(dtype=float)
    d10, d50, d90 = np.percentile(diam, [10, 50, 90])
    span = ((d90 - d10) / d50) if d50 > 1e-9 else 0.0

    return {
        "count": int(len(diam)),
        "mean_um": float(np.mean(diam)),
        "std_um": float(np.std(diam)),
        "min_um": float(np.min(diam)),
        "max_um": float(np.max(diam)),
        "d10_um": float(d10),
        "d50_um": float(d50),
        "d90_um": float(d90),
        "span": float(span),
        "mean_aspect_ratio": float(df["aspect_ratio"].mean()),
        "mean_circularity": float(df["circularity"].mean()),
    }


def build_psd_table(df: pd.DataFrame, bins: int = 15) -> pd.DataFrame:
    """Return histogram counts and cumulative passing % for Particle Size Distribution."""
    columns = ["bin_min_um", "bin_max_um", "count", "pct", "cumulative_pct"]
    if df.empty:
        return pd.DataFrame(columns=columns)

    values = df["diameter_um"].dropna().to_numpy(dtype=float)
    if len(values) == 0:
        return pd.DataFrame(columns=columns)

    counts, edges = np.histogram(values, bins=max(1, int(bins)))
    total = float(len(values))
    pct = counts / total * 100.0
    cumulative_pct = np.cumsum(pct)

    return pd.DataFrame(
        {
            "bin_min_um": np.round(edges[:-1], 2),
            "bin_max_um": np.round(edges[1:], 2),
            "count": counts,
            "pct": np.round(pct, 2),
            "cumulative_pct": np.round(cumulative_pct, 2),
        }
    )
