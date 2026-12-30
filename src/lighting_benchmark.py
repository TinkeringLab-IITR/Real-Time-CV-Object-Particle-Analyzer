"""Week 4: Lighting stress-test benchmark comparing standard Otsu vs. illumination-normalized + CLAHE."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Dict, List, Tuple
import cv2
import numpy as np

from analytics import FilterConfig
from preprocess import PreprocessConfig
from visualize import _make_panel
from watershed import WatershedConfig
from week3_analyzer import analyze_frame_physical


@dataclass
class LightingConditionResult:
    """Benchmark result for a single simulated lighting stress condition."""

    condition: str
    expected_count: int
    standard_count: int
    robust_count: int
    robust_mean_diam_mm: float
    diam_error_mm: float
    passed: bool


def simulate_lighting_conditions(bgr_frame: np.ndarray, seed: int = 42) -> List[Tuple[str, np.ndarray]]:
    """
    Create 6 realistic lighting & camera stress variants from a clean studio image:
      1. Normal Studio (baseline)
      2. Low Light (dim -55%)
      3. Bright Overexposed (+45% gain & offset)
      4. Heavy Directional Shadow (strong left-to-right gradient)
      5. Spotlight Vignette (bright center, dark corners)
      6. High-ISO Sensor Noise (strong Gaussian noise)
    """
    h, w = bgr_frame.shape[:2]
    f = bgr_frame.astype(np.float32)
    rng = np.random.default_rng(seed)

    # 1. Normal
    normal = bgr_frame.copy()

    # 2. Low light (dim)
    dim = np.clip(f * 0.42, 0, 255).astype(np.uint8)

    # 3. Overexposed / washed-out glare
    bright = np.clip(f * 0.65 + 88.0, 0, 255).astype(np.uint8)

    # 4. Heavy directional shadow across the table (1.05x on left -> 0.35x on right)
    grad_x = np.linspace(1.05, 0.35, w, dtype=np.float32)[None, :, None]
    shadow = np.clip(f * grad_x, 0, 255).astype(np.uint8)

    # 5. Spotlight vignette (bright center, dark corners)
    yy, xx = np.ogrid[:h, :w]
    cy, cx = h / 2.0, w / 2.0
    dist_norm = np.sqrt(((xx - cx) / cx) ** 2 + ((yy - cy) / cy) ** 2)
    vignette_mask = np.clip(1.08 - 0.52 * (dist_norm ** 1.6), 0.30, 1.08).astype(np.float32)[:, :, None]
    vignette = np.clip(f * vignette_mask, 0, 255).astype(np.uint8)

    # 6. High-ISO sensor noise
    noise = rng.normal(0.0, 18.0, size=f.shape).astype(np.float32)
    noisy = np.clip(f + noise, 0, 255).astype(np.uint8)

    return [
        ("1. Normal Studio (Baseline)", normal),
        ("2. Low Light (Dim -58%)", dim),
        ("3. Overexposed / Glare", bright),
        ("4. Heavy Directional Shadow", shadow),
        ("5. Spotlight Vignette", vignette),
        ("6. High-ISO Sensor Noise", noisy),
    ]


def run_lighting_benchmark(
    image_path: str,
    output_dir: str,
    expected_count: int = 8,
    ref_diameter_mm: float = 28.0,
) -> Tuple[List[LightingConditionResult], Path, Path]:
    """Run standard vs. lighting-robust pipeline across all 6 conditions and save grid + JSON."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    conditions = simulate_lighting_conditions(img)
    std_prep = PreprocessConfig(blur_kernel=5, use_adaptive=False, normalize_illumination=False, use_clahe=False)
    robust_prep = PreprocessConfig(
        blur_kernel=7,
        use_adaptive=False,
        normalize_illumination=True,
        illumination_sigma=55.0,
        use_clahe=True,
        clahe_clip_limit=2.0,
        morph_kernel=5,
    )
    ws_cfg = WatershedConfig(dist_thresh_ratio=0.65, min_area_px=150.0)
    filter_cfg = FilterConfig(min_area_px=200.0, min_circularity=0.55, min_solidity=0.75)

    results: List[LightingConditionResult] = []
    panels: List[np.ndarray] = []
    baseline_mean_mm = None

    for label, variant in conditions:
        _, _, _, std_stats, _ = analyze_frame_physical(
            variant,
            prep_cfg=std_prep,
            ws_cfg=ws_cfg,
            filter_cfg=filter_cfg,
            use_watershed=True,
            ref_diameter_mm=ref_diameter_mm,
        )
        rob_overlay, _, _, rob_stats, _ = analyze_frame_physical(
            variant,
            prep_cfg=robust_prep,
            ws_cfg=ws_cfg,
            filter_cfg=filter_cfg,
            use_watershed=True,
            ref_diameter_mm=ref_diameter_mm,
        )

        if baseline_mean_mm is None:
            baseline_mean_mm = rob_stats.mean_diam_mm

        diam_err = abs(rob_stats.mean_diam_mm - baseline_mean_mm)
        passed = (rob_stats.count == expected_count) and (diam_err <= 1.2)
        results.append(
            LightingConditionResult(
                condition=label,
                expected_count=expected_count,
                standard_count=std_stats.count,
                robust_count=rob_stats.count,
                robust_mean_diam_mm=round(rob_stats.mean_diam_mm, 2),
                diam_error_mm=round(diam_err, 2),
                passed=passed,
            )
        )

        badge_col = (40, 165, 65) if passed else (35, 50, 215)
        badge_txt = f"{'PASS' if passed else 'FAIL'} | Std:{std_stats.count}/{expected_count} -> Robust:{rob_stats.count}/{expected_count}"
        h_img, w_img = rob_overlay.shape[:2]
        (tw, th), _ = cv2.getTextSize(badge_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
        cv2.rectangle(rob_overlay, (w_img - tw - 26, h_img - th - 26), (w_img - 10, h_img - 8), badge_col, cv2.FILLED)
        cv2.putText(
            rob_overlay,
            badge_txt,
            (w_img - tw - 18, h_img - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        panels.append(_make_panel(rob_overlay, label, panel_size=(460, 345)))

    # Assemble 2x3 benchmark grid with summary banner
    pad = 14
    banner_h = 46
    ph, pw = panels[0].shape[:2]
    grid_h = banner_h + 2 * ph + 3 * pad
    grid_w = 3 * pw + 4 * pad
    canvas = np.full((grid_h, grid_w, 3), 232, dtype=np.uint8)

    passed_all = sum(1 for r in results if r.passed)
    std_passed = sum(1 for r in results if r.standard_count == expected_count)
    cv2.rectangle(canvas, (0, 0), (grid_w, banner_h), (20, 26, 34), cv2.FILLED)
    banner = (
        f"Week 4 Lighting Stress Test  |  Standard Otsu: {std_passed}/6 Exact  |  "
        f"Illumination-Normalized + CLAHE Pipeline: {passed_all}/6 PASS (Max Mean Diam Drift: "
        f"{max(r.diam_error_mm for r in results):.2f} mm)"
    )
    cv2.putText(canvas, banner, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (245, 248, 252), 1, cv2.LINE_AA)

    for idx, panel in enumerate(panels):
        r, c = divmod(idx, 3)
        y = banner_h + pad + r * (ph + pad)
        x = pad + c * (pw + pad)
        canvas[y : y + ph, x : x + pw] = panel

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    png_path = out_path / "week4_lighting_stress_test.png"
    json_path = out_path / "week4_lighting_report.json"

    cv2.imwrite(str(png_path), canvas)
    report_payload: Dict[str, object] = {
        "image": str(image_path),
        "expected_count": expected_count,
        "standard_exact_passes": std_passed,
        "robust_passes": passed_all,
        "total_conditions": len(results),
        "conditions": [asdict(r) for r in results],
    }
    json_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    return results, png_path, json_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Week 4: Lighting stress-test benchmark.")
    parser.add_argument("--input", type=str, default="data/sample_coins.jpg", help="Reference image path.")
    parser.add_argument("--expected-count", type=int, default=8, help="Expected ground-truth object count.")
    parser.add_argument("--ref-mm", type=float, default=28.0, help="Reference object diameter in mm.")
    parser.add_argument("--save-output", type=str, default="outputs/week4", help="Output directory.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    results, png_path, json_path = run_lighting_benchmark(
        image_path=args.input,
        output_dir=args.save_output,
        expected_count=args.expected_count,
        ref_diameter_mm=args.ref_mm,
    )
    print(f"{'Condition':<30} | {'Std Otsu':>8} | {'Robust':>8} | {'Mean (mm)':>9} | {'Drift':>7} | Status")
    print("-" * 82)
    for r in results:
        print(
            f"{r.condition:<30} | {r.standard_count:>4}/{r.expected_count:<3} | "
            f"{r.robust_count:>4}/{r.expected_count:<3} | {r.robust_mean_diam_mm:9.2f} | "
            f"{r.diam_error_mm:5.2f}mm | {'PASS' if r.passed else 'FAIL'}"
        )
    print("-" * 82)
    print(f"Saved grid:   {png_path}")
    print(f"Saved report: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
