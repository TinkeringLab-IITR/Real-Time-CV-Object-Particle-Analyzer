"""Visual pipeline grid builder for inspecting Week 1 preprocessing & contour stages."""

from pathlib import Path
from typing import List, Tuple
import cv2
import numpy as np

from contours import ParticleMetrics


def _to_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img.copy()


def _make_panel(image: np.ndarray, title: str, panel_size: Tuple[int, int]) -> np.ndarray:
    """Resize an image to panel_size and attach a crisp top title bar."""
    pw, ph = panel_size
    header_h = 34
    canvas = np.full((ph + header_h, pw, 3), 245, dtype=np.uint8)

    # Dark header strip
    cv2.rectangle(canvas, (0, 0), (pw, header_h), (32, 37, 44), cv2.FILLED)
    cv2.putText(
        canvas,
        title,
        (12, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (248, 250, 252),
        1,
        cv2.LINE_AA,
    )

    bgr = _to_bgr(image)
    resized = cv2.resize(bgr, (pw, ph), interpolation=cv2.INTER_AREA)
    canvas[header_h:, :] = resized
    cv2.rectangle(canvas, (0, 0), (pw - 1, ph + header_h - 1), (195, 200, 210), 1)
    return canvas


def _make_summary_chart(
    metrics: List[ParticleMetrics],
    panel_size: Tuple[int, int],
) -> np.ndarray:
    """Render a clean size-distribution bar chart & statistics panel in pure OpenCV."""
    pw, ph = panel_size
    chart = np.full((ph, pw, 3), 252, dtype=np.uint8)

    if not metrics:
        cv2.putText(
            chart,
            "No particles detected",
            (24, ph // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (90, 90, 90),
            1,
            cv2.LINE_AA,
        )
        return _make_panel(chart, "6. Size Distribution & Stats", panel_size)

    diams = [m.equiv_diameter_px for m in metrics]
    areas = [m.area_px for m in metrics]
    mean_d = sum(diams) / len(diams)
    min_d, max_d = min(diams), max(diams)

    # Top stats strip
    stats_line1 = f"Total Detected: {len(metrics)}   |   Mean Diam: {mean_d:.1f} px"
    stats_line2 = f"Range: {min_d:.1f} - {max_d:.1f} px   |   Total Area: {sum(areas):.0f} px^2"
    cv2.putText(chart, stats_line1, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (30, 35, 45), 1, cv2.LINE_AA)
    cv2.putText(chart, stats_line2, (16, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (85, 92, 105), 1, cv2.LINE_AA)
    cv2.line(chart, (14, 66), (pw - 14, 66), (220, 224, 232), 1)

    # Horizontal bars for top 10 particles (already sorted largest -> smallest)
    shown = metrics[:10]
    top_y = 84
    bottom_y = ph - 18
    row_h = max(18, (bottom_y - top_y) // max(1, len(shown)))
    bar_left = 54
    bar_right = pw - 78
    bar_span = max(40, bar_right - bar_left)
    scale_max = max(max_d, 1.0)

    for idx, m in enumerate(shown):
        y0 = top_y + idx * row_h
        bar_h = max(10, row_h - 8)
        bar_w = int(round((m.equiv_diameter_px / scale_max) * bar_span))

        cv2.putText(
            chart,
            f"#{m.particle_id}",
            (16, y0 + bar_h - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (45, 50, 60),
            1,
            cv2.LINE_AA,
        )
        # Light track + filled bar
        cv2.rectangle(chart, (bar_left, y0), (bar_right, y0 + bar_h), (235, 239, 246), cv2.FILLED)
        cv2.rectangle(chart, (bar_left, y0), (bar_left + bar_w, y0 + bar_h), (46, 155, 95), cv2.FILLED)
        cv2.putText(
            chart,
            f"{m.equiv_diameter_px:.1f}px",
            (bar_right + 8, y0 + bar_h - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (45, 50, 60),
            1,
            cv2.LINE_AA,
        )

    return _make_panel(chart, "6. Size Distribution & Stats", panel_size)


def build_pipeline_grid(
    original: np.ndarray,
    gray: np.ndarray,
    blurred: np.ndarray,
    mask: np.ndarray,
    annotated: np.ndarray,
    metrics: List[ParticleMetrics],
    panel_size: Tuple[int, int] = (440, 330),
) -> np.ndarray:
    """Assemble a labeled 2x3 visual walkthrough of the Week 1 pipeline."""
    pad = 14
    p1 = _make_panel(original, "1. Original Input", panel_size)
    p2 = _make_panel(gray, "2. Grayscale", panel_size)
    p3 = _make_panel(blurred, "3. Gaussian Blur", panel_size)
    p4 = _make_panel(mask, "4. Binary Mask (Threshold + Morph)", panel_size)
    p5 = _make_panel(annotated, "5. Contours & Measurements", panel_size)
    p6 = _make_summary_chart(metrics, panel_size)

    ph, pw = p1.shape[:2]
    grid_h = 2 * ph + 3 * pad
    grid_w = 3 * pw + 4 * pad
    grid = np.full((grid_h, grid_w, 3), 232, dtype=np.uint8)

    panels = [[p1, p2, p3], [p4, p5, p6]]
    for r in range(2):
        for c in range(3):
            y = pad + r * (ph + pad)
            x = pad + c * (pw + pad)
            grid[y : y + ph, x : x + pw] = panels[r][c]

    return grid


def save_pipeline_outputs(
    output_dir: str,
    original: np.ndarray,
    gray: np.ndarray,
    blurred: np.ndarray,
    mask: np.ndarray,
    annotated: np.ndarray,
    metrics: List[ParticleMetrics],
) -> Tuple[Path, Path]:
    """Save the 2x3 pipeline grid and full-res annotated frame to `output_dir`."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    grid = build_pipeline_grid(original, gray, blurred, mask, annotated, metrics)
    pipeline_file = out_path / "week1_pipeline.png"
    annotated_file = out_path / "week1_annotated.png"

    cv2.imwrite(str(pipeline_file), grid)
    cv2.imwrite(str(annotated_file), annotated)
    return pipeline_file, annotated_file


def _render_distance_heatmap(dist_transform: np.ndarray) -> np.ndarray:
    """Normalize a float32 distance transform to a crisp Turbo/Jet BGR heatmap."""
    norm = cv2.normalize(dist_transform, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    cmap = getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)
    return cv2.applyColorMap(norm, cmap)


def _render_watershed_boundaries(original: np.ndarray, markers: np.ndarray) -> np.ndarray:
    """Highlight watershed ridge lines in bright red over the original frame."""
    overlay = original.copy()
    ridge = (markers == -1).astype(np.uint8) * 255
    ridge = cv2.dilate(ridge, np.ones((3, 3), np.uint8), iterations=1)
    overlay[ridge > 0] = (30, 40, 235)
    return overlay


def build_watershed_grid(
    original: np.ndarray,
    filled_mask: np.ndarray,
    dist_transform: np.ndarray,
    sure_fg: np.ndarray,
    markers: np.ndarray,
    annotated: np.ndarray,
    metrics: List[ParticleMetrics],
    panel_size: Tuple[int, int] = (440, 330),
) -> np.ndarray:
    """Assemble a labeled 2x3 visual walkthrough of the Week 2 Watershed pipeline."""
    pad = 14
    dist_vis = _render_distance_heatmap(dist_transform)
    boundary_vis = _render_watershed_boundaries(original, markers)

    p1 = _make_panel(original, "1. Original Input", panel_size)
    p2 = _make_panel(filled_mask, "2. Filled Binary Mask", panel_size)
    p3 = _make_panel(dist_vis, "3. Distance Transform (Peaks)", panel_size)
    p4 = _make_panel(sure_fg, "4. Sure-Foreground Markers", panel_size)
    p5 = _make_panel(boundary_vis, "5. Watershed Split Boundaries", panel_size)
    p6 = _make_panel(annotated, f"6. Final Separated Output ({len(metrics)})", panel_size)

    ph, pw = p1.shape[:2]
    grid = np.full((2 * ph + 3 * pad, 3 * pw + 4 * pad, 3), 232, dtype=np.uint8)
    panels = [[p1, p2, p3], [p4, p5, p6]]
    for r in range(2):
        for c in range(3):
            y = pad + r * (ph + pad)
            x = pad + c * (pw + pad)
            grid[y : y + ph, x : x + pw] = panels[r][c]
    return grid


def build_touching_comparison(
    naive_annotated: np.ndarray,
    naive_count: int,
    dist_transform: np.ndarray,
    sure_fg: np.ndarray,
    watershed_annotated: np.ndarray,
    watershed_count: int,
    panel_size: Tuple[int, int] = (460, 345),
) -> np.ndarray:
    """Build a crisp 1x3 comparison: Week 1 Contours vs Distance/Markers vs Week 2 Watershed."""
    pad = 14
    dist_vis = _render_distance_heatmap(dist_transform)
    # Overlay sure-foreground peaks in bright white on the distance heatmap
    dist_with_peaks = dist_vis.copy()
    peak_contours, _ = cv2.findContours(sure_fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(dist_with_peaks, peak_contours, -1, (255, 255, 255), 2, cv2.LINE_AA)

    p1 = _make_panel(
        naive_annotated,
        f"Week 1: External Contours (Merged = {naive_count})",
        panel_size,
    )
    p2 = _make_panel(
        dist_with_peaks,
        "Distance Transform + Seed Markers",
        panel_size,
    )
    p3 = _make_panel(
        watershed_annotated,
        f"Week 2: Watershed Separated (Count = {watershed_count})",
        panel_size,
    )

    ph, pw = p1.shape[:2]
    grid = np.full((ph + 2 * pad, 3 * pw + 4 * pad, 3), 232, dtype=np.uint8)
    for c, panel in enumerate([p1, p2, p3]):
        x = pad + c * (pw + pad)
        grid[pad : pad + ph, x : x + pw] = panel
    return grid


def build_tracking_storyboard(
    frames_with_titles: List[Tuple[str, np.ndarray]],
    panel_size: Tuple[int, int] = (460, 345),
) -> np.ndarray:
    """Assemble a 1xN storyboard strip demonstrating real-time tracking & trails over time."""
    pad = 14
    panels = [_make_panel(img, title, panel_size) for title, img in frames_with_titles]
    ph, pw = panels[0].shape[:2]
    n = len(panels)
    grid = np.full((ph + 2 * pad, n * pw + (n + 1) * pad, 3), 232, dtype=np.uint8)
    for idx, panel in enumerate(panels):
        x = pad + idx * (pw + pad)
        grid[pad : pad + ph, x : x + pw] = panel
    return grid
