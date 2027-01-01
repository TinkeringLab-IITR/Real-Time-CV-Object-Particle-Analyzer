import argparse
import csv
import hashlib
import json
import math
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.measurements import measure_particles
from src.mask_contours import contour_instance
from src.segmentation import segment_particles

ROOT = Path(__file__).resolve().parents[1]
DATASET_URL = "https://github.com/by256/emps"
SELECTED_IDS = (
    "ddffc403e3", "4d951b622f", "0384c4e782", "9246d32fe0",
    "22d5aab090", "c61a50a061", "60c63e2383", "f77a745ba2"
)
SETTINGS = {
    "method": "watershed",
    "min_area": 50,
    "seed_ratio": 0.75,
    "repair_mask": False,
    "enhance_contrast": False,
    "adaptive_block_size": 51,
    "adaptive_offset": 5
}
IOU_THRESHOLD = 0.5


def read_image(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unable to decode image: {path}")
    return image


def read_reference(path):
    with Image.open(path) as source:
        labels = np.asarray(source)

    if labels.ndim == 3:
        if labels.shape[2] in (3, 4) and np.array_equal(
            labels[..., 0], labels[..., 1]
        ) and np.array_equal(labels[..., 0], labels[..., 2]):
            labels = labels[..., 0]
        else:
            raise ValueError(
                f"Reference map has non-identical color channels: {path}. "
                "Check the dataset's label encoding before evaluating."
            )

    if labels.ndim != 2 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"Expected a 2D integer instance map: {path}")
    if np.any(labels < 0):
        raise ValueError(f"Reference contains negative IDs: {path}")

    return labels.astype(np.int64, copy=False)


def infer_polarity(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, bright = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    bright = bright > 0

    border = np.zeros(bright.shape, dtype=bool)
    border[[0, -1], :] = True
    border[:, [0, -1]] = True
    bright_border = float(np.mean(bright[border]))
    bright_area = float(np.mean(bright))

    if bright_border < 0.5:
        selected = "light"
    elif bright_border > 0.5:
        selected = "dark"
    else:
        selected = "light" if bright_area <= 0.5 else "dark"

    return selected, bright_border, bright_area


def reference_areas(labels):
    ids, areas = np.unique(labels, return_counts=True)
    return {
        int(label): int(area) for label, area in zip(ids, areas)
        if label != 0
    }


def mask_candidates(instances, labels, areas, threshold=IOU_THRESHOLD):
    candidates = {}
    for index, instance in enumerate(instances):
        pixels = instance.pixels
        actual = labels[instance.slices(labels.shape)]
        overlapping, counts = np.unique(actual[pixels], return_counts=True)
        edges = []

        for label, intersection in zip(overlapping, counts):
            label = int(label)
            if label == 0:
                continue
            union = instance.area + areas[label] - int(intersection)
            iou = int(intersection) / union
            if iou >= threshold:
                edges.append((label, iou))

        candidates[index] = sorted(edges, key=lambda edge: (-edge[1], edge[0]))

    return candidates


def contour_candidates(contours, labels, areas, threshold=IOU_THRESHOLD):
    instances = [contour_instance(c, labels.shape) for c in contours]
    return mask_candidates(instances, labels, areas, threshold)


def maximum_matching(candidates):
    gt_match = {}
    prediction_match = {}
    scores = {
        (pred, label): iou
        for pred, edges in candidates.items()
        for label, iou in edges
    }

    order = sorted(
        candidates,
        key=lambda pred: (
            -max((iou for _, iou in candidates[pred]), default=0), pred
        )
    )

    for start in order:
        queue = deque([start])
        visited_predictions = {start}
        parent = {}
        free_label = None

        while queue and free_label is None:
            pred = queue.popleft()
            for label, _ in candidates[pred]:
                if label in parent:
                    continue
                parent[label] = pred

                if label not in gt_match:
                    free_label = label
                    break

                other = gt_match[label]
                if other not in visited_predictions:
                    visited_predictions.add(other)
                    queue.append(other)

        if free_label is None:
            continue

        label = free_label
        while label is not None:
            pred = parent[label]
            old_label = prediction_match.get(pred)
            gt_match[label] = pred
            prediction_match[pred] = label
            label = old_label

    return sorted(
        (pred, label, scores[(pred, label)])
        for pred, label in prediction_match.items()
    )


def detection_metrics(tp, fp, fn):
    return {
        "precision_pct": 100 * tp / (tp + fp) if tp + fp else None,
        "recall_pct": 100 * tp / (tp + fn) if tp + fn else None,
        "f1_pct": 200 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    }


def evaluate_instances(contours, measurements, labels, threshold=IOU_THRESHOLD, instances=None):
    if instances is None:
        instances = [contour_instance(c, labels.shape) for c in contours]
    elif contours is not None and len(contours) != len(instances):
        raise ValueError("Contour and instance mask counts must match")
    return evaluate_masks(instances, measurements, labels, threshold)


def evaluate_masks(instances, measurements, labels, threshold=IOU_THRESHOLD):
    if not 0 < threshold <= 1:
        raise ValueError("IoU threshold must be in (0, 1].")

    measurement_by_id = {
        int(particle["particle_id"]) - 1: particle for particle in measurements
    }
    if set(measurement_by_id) != set(range(len(instances))):
        raise ValueError("Each detected instance must have one measurement.")

    for index, instance in enumerate(instances):
        if measurement_by_id[index]["area_px2"] != instance.area:
            raise ValueError("Measured area differs from the evaluated instance mask")
    areas = reference_areas(labels)
    candidates = mask_candidates(instances, labels, areas, threshold)
    matched = maximum_matching(candidates)
    matches = []

    for prediction_index, label, iou in matched:
        reference_diameter = math.sqrt(4 * areas[label] / math.pi)
        predicted_diameter = measurement_by_id[prediction_index]["diameter_px"]

        matches.append({
            "reference_id": label,
            "detected_id": prediction_index + 1,
            "iou": iou,
            "reference_diameter_px": reference_diameter,
            "detected_diameter_px": predicted_diameter,
            "diameter_abs_error_pct": (
                100 * abs(predicted_diameter - reference_diameter)
                / reference_diameter
            )
        })

    tp = len(matches)
    fp = len(instances) - tp
    fn = len(areas) - tp
    return {
        "reference_count": len(areas),
        "detected_count": len(instances),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        **detection_metrics(tp, fp, fn),
        "mean_matched_iou": (
            float(np.mean([match["iou"] for match in matches])) if matches else None
        ),
        "mean_matched_diameter_error_pct": (
            float(np.mean([
                match["diameter_abs_error_pct"] for match in matches
            ])) if matches else None
        )
    }, matches


def aggregation(rows, matches):
    summary = []

    for method in ("otsu", "adaptive"):
        selected = [row for row in rows if row["threshold"] == method]
        selected_matches = [
            match for match in matches if match["threshold"] == method
        ]
        totals = {
            key: sum(row[key] for row in selected)
            for key in ("reference_count", "detected_count", "tp", "fp", "fn")
        }
        f1_values = [row["f1_pct"] for row in selected if row["f1_pct"] is not None]

        summary.append({
            "threshold": method,
            "image_count": len(selected),
            **totals,
            **detection_metrics(totals["tp"], totals["fp"], totals["fn"]),
            "macro_f1_pct": float(np.mean(f1_values)) if f1_values else None,
            "mean_matched_iou": (
                float(np.mean([m["iou"] for m in selected_matches]))
                if selected_matches else None
            ),
            "mean_matched_diameter_error_pct": (
                float(np.mean([m["diameter_abs_error_pct"] for m in selected_matches]))
                if selected_matches else None
            ),
            "mean_processing_time_ms": (
                float(np.mean([row["processing_time_ms"] for row in selected]))
                if selected else None
            )
        })

    return summary


def write_csv(path, rows, fieldnames=None):
    if fieldnames is None:
        fieldnames = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: round(value, 6) if isinstance(value, float) else value
                for key, value in row.items()
            })


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_benchmark(data_root):
    ids = tuple(
        line.strip() for line in
        (data_root / "selected_ids.txt").read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    )
    split_ids = tuple(
        line.strip() for line in
        (data_root / "test.csv").read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    )
    if ids != SELECTED_IDS or split_ids[:len(SELECTED_IDS)] != SELECTED_IDS:
        raise ValueError("The eight preselected EMPS test IDs do not match the manifest.")

    rows, matches, manifest = [], [], []

    for image_id in ids:
        image_path = data_root / "images" / f"{image_id}.png"
        label_path = data_root / "segmaps" / f"{image_id}.png"
        image = read_image(image_path)
        polarity, border_fraction, bright_fraction = infer_polarity(image)
        labels = read_reference(label_path)

        if labels.shape != image.shape[:2]:
            raise ValueError(f"Image/reference dimensions differ: {image_id}")

        manifest.append({
            "image_id": image_id,
            "polarity": polarity,
            "bright_border_fraction": border_fraction,
            "bright_foreground_fraction": bright_fraction,
            "image_sha256": sha256(image_path),
            "reference_sha256": sha256(label_path)
        })

        print(f"{image_id} | {image.shape[1]} x {image.shape[0]} | polarity={polarity}", flush=True)

        for method in ("otsu", "adaptive"):
            start = time.perf_counter()
            contours, _, instances = segment_particles(
                image, polarity=polarity, threshold_method=method, return_instances=True, **SETTINGS
            )
            measurements = measure_particles(contours, image.shape, instances=instances)
            elapsed = (time.perf_counter() - start) * 1000

            result, details = evaluate_instances(contours, measurements, labels, instances=instances)
            rows.append({
                "image_id": image_id,
                "threshold": method,
                "polarity": polarity,
                "width_px": image.shape[1],
                "height_px": image.shape[0],
                **result,
                "processing_time_ms": elapsed
            })
            matches.extend({
                "image_id": image_id,
                "threshold": method,
                **detail
            } for detail in details)
            print(
                f"  {method:8s} reference={result['reference_count']:4d} "
                f"detected={result['detected_count']:4d} "
                f"TP={result['tp']:4d} FP={result['fp']:4d} FN={result['fn']:4d} "
                f"F1={result['f1_pct'] if result['f1_pct'] is not None else 0:.2f}%",
                flush=True
            )

    summary = aggregation(rows, matches)
    output = data_root / "results"
    output.mkdir(parents=True, exist_ok=True)

    write_csv(output / "per_image.csv", rows)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "matches.csv", matches, [
        "image_id", "threshold", "reference_id", "detected_id", "iou",
        "reference_diameter_px", "detected_diameter_px", "diameter_abs_error_pct"
    ])
    (output / "protocol.json").write_text(json.dumps({
        "dataset_url": DATASET_URL,
        "selection": "First eight IDs from the published EMPS test split",
        "iou_threshold": IOU_THRESHOLD,
        "prediction_geometry": "Preserved per-instance pixel masks",
        "segmentation_settings": SETTINGS,
        "polarity_rule": (
            "Choose the Otsu foreground class occupying less image border; "
            "break a border tie using the smaller foreground area."
        ),
        "reference_scope": "All nonzero instance IDs, including small and clipped instances",
        "images": manifest,
        "opencv_version": cv2.__version__
    }, indent=2), encoding="utf-8")

    print("\nFinal summary (micro-averaged across the eight images):")
    for row in summary:
        def fmt(value):
            return f"{value:.2f}%" if value is not None else "N/A"
        print(
            f"{row['threshold']:8s} | Precision {fmt(row['precision_pct'])} "
            f"| Recall {fmt(row['recall_pct'])} | F1 {fmt(row['f1_pct'])}"
        )

    print(f"\nSaved benchmark files to: {output}")
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description="Evaluate ParticleLens on eight EMPS test images.")
    parser.add_argument(
        "--data-root", type=Path, default=ROOT / "outputs" / "emps_validation"
    )
    args = parser.parse_args()
    run_benchmark(args.data_root)


if __name__ == "__main__":
    main()
