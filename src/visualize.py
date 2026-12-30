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


# ---------------------------------------------------------------------------
# Week 3: Calibrated physical overlay (mm + scale bar) & 2x2 Analytics Dashboard
# ---------------------------------------------------------------------------

SIZE_CLASS_COLORS = {
    "Large": (55, 175, 75),    # Emerald green (BGR)
    "Medium": (215, 140, 35),  # Sky/steel blue (BGR)
    "Small": (185, 75, 195),   # Purple/magenta (BGR)
}
REFERENCE_COLOR = (0, 185, 245)  # Gold/amber (BGR)


def _choose_scale_bar_mm(pixels_per_mm: float, frame_width: int) -> float:
    """Pick a clean round physical scale-bar length occupying ~15-25% of frame width."""
    target_mm = (frame_width * 0.18) / max(pixels_per_mm, 1e-6)
    candidates = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 25.0, 50.0, 100.0, 200.0]
    return min(candidates, key=lambda c: abs(c - target_mm))


def annotate_calibrated_frame(
    bgr_frame: np.ndarray,
    contours: List[np.ndarray],
    physical_metrics,
    calibration,
    stats,
) -> np.ndarray:
    """
    Draw calibrated mm diameter tags, color-coded size classes, a gold highlight on the
    reference object, a live summary HUD, and a physical millimeter scale bar.
    """
    annotated = bgr_frame.copy()
    h, w = annotated.shape[:2]

    for contour, m in zip(contours, physical_metrics):
        color = REFERENCE_COLOR if m.is_reference else SIZE_CLASS_COLORS.get(m.size_class, (60, 180, 75))
        x, y, bw, bh = m.bbox
        cx, cy = m.centroid

        thickness = 3 if m.is_reference else 2
        cv2.drawContours(annotated, [contour], -1, color, thickness, cv2.LINE_AA)
        cv2.rectangle(annotated, (x, y), (x + bw, y + bh), color, 1)
        cv2.circle(annotated, (cx, cy), 3, (0, 65, 235), -1, cv2.LINE_AA)

        prefix = f"REF #{m.particle_id}" if m.is_reference else f"#{m.particle_id}"
        label = f"{prefix} {m.equiv_diameter_mm:.1f}mm"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        lx = min(max(4, x), max(4, w - tw - 10))
        ly = max(th + 46, y - 5)

        bg_col = (24, 34, 48) if not m.is_reference else (20, 48, 72)
        cv2.rectangle(
            annotated,
            (lx - 3, ly - th - 4),
            (lx + tw + 4, ly + baseline),
            bg_col,
            cv2.FILLED,
        )
        cv2.putText(
            annotated,
            label,
            (lx + 1, ly - 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # Top calibrated HUD bar
    hud = (
        f"Objects: {stats.count}  |  "
        f"Scale: {calibration.pixels_per_mm:.2f} px/mm  |  "
        f"Mean: {stats.mean_diam_mm:.1f} mm  |  "
        f"D50: {stats.d50_mm:.1f} mm"
    )
    (hw, hh), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
    cv2.rectangle(annotated, (8, 8), (24 + hw, 24 + hh), (20, 24, 30), cv2.FILLED)
    cv2.putText(
        annotated,
        hud,
        (16, 17 + hh),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    # Physical millimeter scale bar (bottom-left)
    bar_mm = _choose_scale_bar_mm(calibration.pixels_per_mm, w)
    bar_px = max(24, int(round(bar_mm * calibration.pixels_per_mm)))
    bar_x0 = 18
    bar_x1 = min(w - 20, bar_x0 + bar_px)
    bar_y = h - 22
    bar_label = f"{bar_mm:g} mm"
    (lw, lh), _ = cv2.getTextSize(bar_label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
    box_right = max(bar_x1 + 12, bar_x0 + lw + 18)
    cv2.rectangle(annotated, (bar_x0 - 8, bar_y - lh - 18), (box_right, bar_y + 10), (20, 24, 30), cv2.FILLED)
    cv2.line(annotated, (bar_x0, bar_y), (bar_x1, bar_y), (255, 255, 255), 3)
    cv2.line(annotated, (bar_x0, bar_y - 5), (bar_x0, bar_y + 5), (255, 255, 255), 2)
    cv2.line(annotated, (bar_x1, bar_y - 5), (bar_x1, bar_y + 5), (255, 255, 255), 2)
    cv2.putText(
        annotated,
        bar_label,
        (bar_x0 + max(0, (bar_x1 - bar_x0 - lw) // 2), bar_y - 9),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return annotated


def _render_histogram_panel(
    physical_metrics,
    stats,
    panel_size: Tuple[int, int],
) -> np.ndarray:
    pw, ph = panel_size
    body = np.full((ph, pw, 3), 252, dtype=np.uint8)
    left, right, top, bottom = 52, pw - 24, 28, ph - 42
    plot_w = right - left
    plot_h = bottom - top

    cv2.rectangle(body, (left, top), (right, bottom), (215, 220, 228), 1)
    if not physical_metrics:
        cv2.putText(body, "No particles detected", (left + 20, ph // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90, 90, 90), 1, cv2.LINE_AA)
        return _make_panel(body, "2. Diameter Distribution (mm) & D10/D50/D90", panel_size)

    diams = np.array([m.equiv_diameter_mm for m in physical_metrics], dtype=np.float64)
    d_min = max(0.0, float(np.min(diams)) * 0.85)
    d_max = float(np.max(diams)) * 1.10
    if d_max <= d_min:
        d_max = d_min + 1.0

    n_bins = min(8, max(5, len(diams)))
    counts, bin_edges = np.histogram(diams, bins=n_bins, range=(d_min, d_max))
    max_count = max(1, int(np.max(counts)))

    # Horizontal gridlines
    for step in range(0, max_count + 1):
        y = int(round(bottom - (step / float(max_count)) * (plot_h - 14)))
        cv2.line(body, (left, y), (right, y), (236, 240, 246), 1)
        cv2.putText(body, str(step), (20, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (80, 88, 100), 1, cv2.LINE_AA)

    # Histogram bars
    bar_slot = plot_w / float(n_bins)
    for i, cnt in enumerate(counts):
        x0 = int(round(left + i * bar_slot + 4))
        x1 = int(round(left + (i + 1) * bar_slot - 4))
        bh = int(round((cnt / float(max_count)) * (plot_h - 14)))
        if cnt > 0 and x1 > x0:
            cv2.rectangle(body, (x0, bottom - bh), (x1, bottom), (195, 130, 55), cv2.FILLED)
            cv2.rectangle(body, (x0, bottom - bh), (x1, bottom), (140, 85, 25), 1)

    # Vertical percentile markers: D10, D50, D90 with crisp white pill backgrounds
    markers = [
        ("D10", stats.d10_mm, (165, 65, 185), 0),
        ("D50", stats.d50_mm, (25, 135, 60), 1),
        ("D90", stats.d90_mm, (25, 55, 215), 2),
    ]
    for name, val, col, idx in markers:
        px = int(round(left + ((val - d_min) / (d_max - d_min)) * plot_w))
        px = max(left + 2, min(right - 2, px))
        for yy in range(top + 2, bottom, 8):
            cv2.line(body, (px, yy), (px, min(bottom, yy + 4)), col, 2)
        lbl = f"{name}:{val:.1f}"
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        lx = min(right - tw - 6, max(left + 4, px - tw // 2))
        ly = top + 14 + (idx % 2) * 18
        cv2.rectangle(body, (lx - 3, ly - th - 3), (lx + tw + 3, ly + 3), (255, 255, 255), cv2.FILLED)
        cv2.rectangle(body, (lx - 3, ly - th - 3), (lx + tw + 3, ly + 3), col, 1)
        cv2.putText(body, lbl, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)

    # X-axis ticks (mm)
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        val = d_min + frac * (d_max - d_min)
        x = int(round(left + frac * plot_w))
        cv2.line(body, (x, bottom), (x, bottom + 4), (110, 118, 130), 1)
        tx = min(right - 36, max(left - 6, x - 16))
        cv2.putText(body, f"{val:.1f}", (tx, bottom + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80, 88, 100), 1, cv2.LINE_AA)
    cv2.putText(body, "Equivalent Diameter (mm)", (left + plot_w // 2 - 76, ph - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 68, 80), 1, cv2.LINE_AA)

    return _make_panel(body, "2. Diameter Distribution (mm) & D10/D50/D90", panel_size)


def _render_scatter_panel(
    physical_metrics,
    panel_size: Tuple[int, int],
) -> np.ndarray:
    pw, ph = panel_size
    body = np.full((ph, pw, 3), 252, dtype=np.uint8)
    left, right, top, bottom = 56, pw - 24, 30, ph - 42
    plot_w = right - left
    plot_h = bottom - top
    cv2.rectangle(body, (left, top), (right, bottom), (215, 220, 228), 1)

    if not physical_metrics:
        return _make_panel(body, "3. Area (mm^2) vs. Circularity by Class", panel_size)

    areas = [m.area_mm2 for m in physical_metrics]
    a_min = max(0.0, min(areas) * 0.80)
    a_max = max(areas) * 1.12
    if a_max <= a_min:
        a_max = a_min + 1.0

    # Y-axis: circularity from 0.5 to 1.02
    c_min, c_max = 0.50, 1.02
    for c_tick in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        y = int(round(bottom - ((c_tick - c_min) / (c_max - c_min)) * plot_h))
        cv2.line(body, (left, y), (right, y), (236, 240, 246), 1)
        cv2.putText(body, f"{c_tick:.1f}", (18, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80, 88, 100), 1, cv2.LINE_AA)

    # Legend in top-left inside plot
    legend_items = [("REF", REFERENCE_COLOR), ("Large", SIZE_CLASS_COLORS["Large"]), ("Med", SIZE_CLASS_COLORS["Medium"]), ("Small", SIZE_CLASS_COLORS["Small"])]
    lx = left + 8
    for lname, lcol in legend_items:
        cv2.circle(body, (lx + 5, top - 11), 4, lcol, -1, cv2.LINE_AA)
        cv2.putText(body, lname, (lx + 13, top - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (60, 68, 80), 1, cv2.LINE_AA)
        lx += 78

    placed_scatter_labels: List[Tuple[int, int]] = []
    for m in physical_metrics:
        px = int(round(left + ((m.area_mm2 - a_min) / (a_max - a_min)) * plot_w))
        c_clamped = max(c_min, min(c_max, m.circularity))
        py = int(round(bottom - ((c_clamped - c_min) / (c_max - c_min)) * plot_h))
        col = REFERENCE_COLOR if m.is_reference else SIZE_CLASS_COLORS.get(m.size_class, (60, 180, 75))
        cv2.circle(body, (px, py), 7 if m.is_reference else 6, col, -1, cv2.LINE_AA)
        cv2.circle(body, (px, py), 7 if m.is_reference else 6, (40, 45, 55), 1, cv2.LINE_AA)

        lx = min(right - 26, px + 8)
        ly = max(top + 12, py + 4)
        for dy in (0, -14, 15, -28, 29):
            cand_y = max(top + 12, min(bottom - 6, py + 4 + dy))
            if not any(abs(lx - ox) < 26 and abs(cand_y - oy) < 13 for ox, oy in placed_scatter_labels):
                ly = cand_y
                break
        placed_scatter_labels.append((lx, ly))
        cv2.putText(body, f"#{m.particle_id}", (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (50, 56, 68), 1, cv2.LINE_AA)

    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        val = a_min + frac * (a_max - a_min)
        x = int(round(left + frac * plot_w))
        cv2.line(body, (x, bottom), (x, bottom + 4), (110, 118, 130), 1)
        tx = min(right - 38, max(left - 6, x - 16))
        cv2.putText(body, f"{val:.0f}", (tx, bottom + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80, 88, 100), 1, cv2.LINE_AA)
    cv2.putText(body, "Particle Area (mm^2)", (left + plot_w // 2 - 64, ph - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 68, 80), 1, cv2.LINE_AA)

    return _make_panel(body, "3. Area (mm^2) vs. Circularity by Class", panel_size)


def _render_stats_card_panel(
    calibration,
    stats,
    filter_report,
    panel_size: Tuple[int, int],
) -> np.ndarray:
    pw, ph = panel_size
    body = np.full((ph, pw, 3), 252, dtype=np.uint8)

    y = 32
    line_gap = 27
    rows = [
        ("Calibration Method", f"{calibration.method} (REF #{calibration.reference_id} = {calibration.reference_known_mm:.1f} mm)"),
        ("Spatial Scale", f"{calibration.pixels_per_mm:.3f} px/mm  ({calibration.mm_per_pixel:.4f} mm/px)"),
        ("Detected / Filtered", f"{stats.count} kept  |  {filter_report.rejected_count if filter_report else 0} noise/artifacts rejected"),
        ("Mean Diameter", f"{stats.mean_diam_mm:.2f} +/- {stats.std_diam_mm:.2f} mm"),
        ("Percentiles (D10 / D50 / D90)", f"{stats.d10_mm:.2f}  /  {stats.d50_mm:.2f}  /  {stats.d90_mm:.2f} mm"),
        ("Min / Max Diameter", f"{stats.min_diam_mm:.2f} mm  -  {stats.max_diam_mm:.2f} mm"),
        ("Total / Mean Area", f"{stats.total_area_mm2:.1f} mm^2  (mean {stats.mean_area_mm2:.1f} mm^2)"),
        ("Mean Circularity / Solidity", f"{stats.mean_circularity:.3f}  /  {stats.mean_solidity:.3f}"),
        ("Size Buckets (S / M / L)", f"Small: {stats.size_buckets.get('Small', 0)}   Med: {stats.size_buckets.get('Medium', 0)}   Large: {stats.size_buckets.get('Large', 0)}"),
    ]

    for idx, (k, v) in enumerate(rows):
        if idx % 2 == 0:
            cv2.rectangle(body, (14, y - 18), (pw - 14, y + 8), (242, 245, 250), cv2.FILLED)
        cv2.putText(body, k, (22, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (75, 84, 98), 1, cv2.LINE_AA)
        cv2.putText(body, v, (250, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (25, 32, 42), 1, cv2.LINE_AA)
        y += line_gap

    return _make_panel(body, "4. Calibration, Filtering & Distribution Summary", panel_size)


def build_week3_analytics_dashboard(
    calibrated_overlay: np.ndarray,
    physical_metrics,
    calibration,
    stats,
    filter_report=None,
    panel_size: Tuple[int, int] = (620, 360),
) -> np.ndarray:
    """Assemble a crisp 2x2 Week 3 calibrated measurement & statistics dashboard."""
    pad = 14
    p1 = _make_panel(calibrated_overlay, "1. Calibrated Detection & Physical Scale Bar (mm)", panel_size)
    p2 = _render_histogram_panel(physical_metrics, stats, panel_size)
    p3 = _render_scatter_panel(physical_metrics, panel_size)
    p4 = _render_stats_card_panel(calibration, stats, filter_report, panel_size)

    ph, pw = p1.shape[:2]
    grid = np.full((2 * ph + 3 * pad, 2 * pw + 3 * pad, 3), 232, dtype=np.uint8)
    panels = [[p1, p2], [p3, p4]]
    for r in range(2):
        for c in range(2):
            y = pad + r * (ph + pad)
            x = pad + c * (pw + pad)
            grid[y : y + ph, x : x + pw] = panels[r][c]
    return grid
