import argparse
import json
import time
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np
import skimage

from src.measurements import measure_particles
from src.real_benchmark import (
    SELECTED_IDS, SETTINGS, IOU_THRESHOLD, DATASET_URL, ROOT,
    read_image, read_reference, infer_polarity, evaluate_instances,
    detection_metrics, write_csv, sha256
)
from src.segmentation import segment_particles

HOLDOUT_IDS = (
    "4e13b5c5f8", "5a25d179cc", "ffae2f363e", "e2d9d3d783",
    "40afb05b44", "516b2f0aa8", "c0fcfec15c", "a880175367"
)
BASE_URL = "https://raw.githubusercontent.com/by256/emps/main"
PROFILES = {
    "baseline_otsu": {**SETTINGS, "threshold_method": "otsu"},
    "baseline_adaptive": {**SETTINGS, "threshold_method": "adaptive"},
    "local_peak": {
        **SETTINGS, "method": "peak_watershed", "threshold_method": "otsu",
        "repair_mask": True, "blur_sigma": 2.5, "peak_prominence": 3.0
    },
    "edge": {
        "method": "edge_watershed", "min_area": 50, "edge_sigma": 2.5,
        "edge_prominence": 4.0, "edge_quantile": 0.9, "edge_support": 0.7
    }
}


def download_file(url, destination):
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    try:
        with urlopen(url, timeout=60) as response:
            temporary.write_bytes(response.read())
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def split_ids(data_root, split, download=False):
    if download:
        download_file(BASE_URL + "/test.csv", data_root / "test.csv")
    published = tuple(
        line.strip() for line in
        (data_root / "test.csv").read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    )
    if published[:16] != SELECTED_IDS + HOLDOUT_IDS:
        raise ValueError("The published split differs from the frozen first 16 IDs.")
    return SELECTED_IDS if split == "development" else HOLDOUT_IDS


def run(data_root, split, download=False):
    ids = split_ids(data_root, split, download)
    rows, matches, manifest = [], [], []
    for image_id in ids:
        image_path = data_root / "images" / f"{image_id}.png"
        label_path = data_root / "segmaps" / f"{image_id}.png"
        if download:
            for folder, path in (("images", image_path), ("segmaps", label_path)):
                download_file(f"{BASE_URL}/{folder}/{image_id}.png", path)
        image = read_image(image_path)
        reference = read_reference(label_path)
        if reference.shape != image.shape[:2]:
            raise ValueError(f"Image/reference dimensions differ: {image_id}")
        polarity, border, fraction = infer_polarity(image)
        manifest.append({
            "image_id": image_id, "automatic_polarity": polarity,
            "bright_border_fraction": border, "bright_fraction": fraction,
            "image_sha256": sha256(image_path), "reference_sha256": sha256(label_path)
        })
        print(f"{image_id} | polarity={polarity}", flush=True)
        for name, profile in PROFILES.items():
            start = time.perf_counter()
            contours, _, instances = segment_particles(image, polarity=polarity, return_instances=True, **profile)
            measurements = measure_particles(contours, image.shape, instances=instances)
            elapsed = (time.perf_counter() - start) * 1000
            result, details = evaluate_instances(contours, measurements, reference, instances=instances)
            rows.append({
                "split": split, "image_id": image_id, "profile": name,
                "polarity": "not_applicable" if name == "edge" else polarity,
                **result, "processing_time_ms": elapsed
            })
            matches.extend({"split": split, "image_id": image_id,
                            "profile": name, **item} for item in details)
            print(f"  {name:18s} TP={result['tp']:3d} FP={result['fp']:3d} "
                  f"FN={result['fn']:3d} F1={result['f1_pct'] or 0:.2f}%", flush=True)
    summary = []
    for name in PROFILES:
        subset = [row for row in rows if row["profile"] == name]
        details = [match for match in matches if match["profile"] == name]
        totals = {key: sum(row[key] for row in subset) for key in ("tp", "fp", "fn")}
        valid = [row["f1_pct"] for row in subset if row["f1_pct"] is not None]
        summary.append({
            "split": split, "profile": name, "image_count": len(subset),
            **totals, **detection_metrics(**totals),
            "macro_f1_pct": float(np.mean(valid)) if valid else None,
            "mean_matched_iou": float(np.mean([m["iou"] for m in details])) if details else None,
            "mean_matched_diameter_error_pct": float(np.mean([
                m["diameter_abs_error_pct"] for m in details
            ])) if details else None,
            "mean_processing_time_ms": float(np.mean([row["processing_time_ms"] for row in subset]))
        })
    destination = data_root / "final_results" / split
    destination.mkdir(parents=True, exist_ok=True)
    write_csv(destination / "per_image.csv", rows)
    write_csv(destination / "summary.csv", summary)
    write_csv(destination / "matches.csv", matches, [
        "split", "image_id", "profile", "reference_id", "detected_id", "iou",
        "reference_diameter_px", "detected_diameter_px", "diameter_abs_error_pct"
    ])
    (destination / "protocol.json").write_text(json.dumps({
        "dataset": DATASET_URL, "split": split,
        "selection": "First 8 published test IDs used for development; IDs 9–16 reserved for holdout",
        "iou_threshold": IOU_THRESHOLD, "profiles": PROFILES,
        "prediction_geometry": "Preserved per-instance pixel masks",
        "polarity_rule": "Identical automatic border heuristic; no per-image overrides",
        "opencv_version": cv2.__version__, "scikit_image_version": skimage.__version__,
        "manifest": manifest
    }, indent=2), encoding="utf-8")
    print("\nMicro-averaged results:")
    for row in summary:
        def fmt(value):
            return f"{value:.2f}%" if value is not None else "N/A"
        print(f"{row['profile']:18s} Precision={fmt(row['precision_pct'])} "
              f"Recall={fmt(row['recall_pct'])} F1={fmt(row['f1_pct'])}")
    print(f"Saved to {destination}")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("development", "holdout"), default="holdout")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--data-root", type=Path, default=ROOT / "outputs" / "emps_validation")
    args = parser.parse_args()
    run(args.data_root, args.split, args.download)


if __name__ == "__main__":
    main()
