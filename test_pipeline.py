"""Quick smoke test for the modular CV pipeline (`analysis.py`).

Run after installing requirements:
    python test_pipeline.py
"""

from pathlib import Path

import cv2

from analysis import analyze_frame, build_psd_table, compute_psd_stats, load_model


def main() -> None:
    samples = sorted(Path("sample_images").glob("*.jpg"))
    if not samples:
        raise SystemExit("No sample images found in sample_images/.")

    img = cv2.imread(str(samples[0]))
    if img is None:
        raise SystemExit(f"Failed to read {samples[0]}")

    for method in ("contours", "watershed"):
        df, overlay = analyze_frame(img, method=method, microns_per_px=0.5)
        stats = compute_psd_stats(df)
        psd = build_psd_table(df, bins=10)
        assert overlay.shape == img.shape
        print(
            f"[{method:9s}] particles={stats['count']:4d} | "
            f"D50={stats['d50_um']:.2f} um | bins={len(psd)}"
        )

    weights = Path("weights/best.pt")
    if weights.exists():
        model = load_model(weights)
        df, overlay = analyze_frame(img, method="yolo", model=model, microns_per_px=0.5)
        stats = compute_psd_stats(df)
        psd = build_psd_table(df, bins=10)
        assert overlay.shape == img.shape
        print(
            f"[{'yolo':9s}] particles={stats['count']:4d} | "
            f"D50={stats['d50_um']:.2f} um | bins={len(psd)}"
        )
    else:
        print("[yolo     ] skipped (weights/best.pt not found)")


if __name__ == "__main__":
    main()
