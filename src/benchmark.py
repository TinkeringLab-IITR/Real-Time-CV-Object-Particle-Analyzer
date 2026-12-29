"""Evaluate independent YOLO masks against original EMPS IDs, one image at a time."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .config import get_private_path
from .measurements import measure_instance_map
from .particle_model import ParticleModel
from .yolo_dataset import read_mask, read_splits


# Frozen Module 8 prediction settings. NMS IoU is separate from the match threshold.
SETTINGS = {"conf": 0.25, "iou": 0.70, "imgsz": 640, "max_det": 600}
SIZES = ("area_px2", "diameter_px", "aspect_ratio")
EXAMPLES = {"406975041a.png", "9c4905d020.png", "80719af02f.png", "33f8a59619.png"}


def match_masks(gt, result):
    """Maximize the number of one-to-one IoUs strictly above 0.5, then their sum."""
    if gt.shape != result.shape or gt.ndim != 2 or gt.dtype.kind not in "ui":
        raise ValueError("Expected an integer instance map of the original image shape")
    ids, areas = np.unique(gt, return_counts=True)
    ids, areas = ids[ids > 0], areas[ids > 0]
    foreground = np.zeros_like(gt, dtype=bool)
    ious = np.zeros((len(ids), len(result.particles)))
    for j, obj in enumerate(result.particles):
        inside = obj.mask.astype(bool)
        foreground[obj.region] |= inside
        covered = gt[obj.region][inside]
        hits = np.searchsorted(ids, covered[covered > 0])
        intersection = np.bincount(hits, minlength=len(ids))
        ious[:, j] = intersection / (areas + covered.size - intersection)
    good = ious > 0.5
    score = good * (min(ious.shape) + 1 + ious)
    rows, cols = linear_sum_assignment(-score)
    matches = [(int(ids[r]), int(c + 1), float(ious[r, c]))
               for r, c in zip(rows, cols) if good[r, c]]
    truth = gt > 0
    both = int((foreground & truth).sum())
    total = int(foreground.sum() + truth.sum())
    tp = len(matches)
    n, m = ious.shape
    stats = dict(gt_count=n, predicted_count=m, absolute_count_error=abs(n - m),
                 TP=tp, FP=m - tp, FN=n - tp, F1=2 * tp / max(n + m, 1),
                 foreground_iou=both / (total - both) if total else 1.0,
                 dice=2 * both / total if total else 1.0)
    return stats, matches


def score_image(name, gt, result):
    stats, matches = match_masks(gt, result)
    true = measure_instance_map(gt).set_index("particle_id")
    table = result.table()
    table.insert(0, "filename", name)
    pred = table.set_index("particle_id")
    errors = []
    for truth_id, pred_id, overlap in matches:
        pair = dict(filename=name, gt_id=truth_id, particle_id=pred_id, mask_iou=overlap)
        for size in SIZES:
            pair["gt_" + size] = true.at[truth_id, size]
            pair["pred_" + size] = pred.at[pred_id, size]
            pair["error_" + size] = abs(pair["gt_" + size] - pair["pred_" + size])
        errors.append(pair)
    return dict(filename=name, **stats), table, errors


def summarize(images, pairs):
    tp, fp, fn = (int(images[c].sum()) for c in ("TP", "FP", "FN"))
    report = dict(
        images=len(images), ground_truth=tp + fn, predictions=tp + fp,
        count_mae=float(images.absolute_count_error.mean()),
        exact_counts=int((images.absolute_count_error == 0).sum()),
        TP=tp, FP=fp, FN=fn,
        precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
        micro_F1=2 * tp / max(2 * tp + fp + fn, 1), macro_F1=float(images.F1.mean()),
        foreground_iou=float(images.foreground_iou.mean()), dice=float(images.dice.mean()),
    )
    for size in SIZES:
        error = pairs["error_" + size].dropna()
        report[size + "_mae"] = float(error.mean()) if len(error) else None
        report[size + "_pairs"] = len(error)
    return report


def evaluate(model, raw, names, out, split, settings):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows, tables, errors = [], [], []
    for i, name in enumerate(names, 1):
        frame = cv2.imread(str(raw / "images" / name), cv2.IMREAD_COLOR)
        gt = read_mask(raw, name)
        result = model.analyze(frame, **settings)
        stats, table, pairs = score_image(name, gt, result)
        rows.append(stats)
        if len(table):
            tables.append(table)
        errors.extend(pairs)
        if split == "val" and name in EXAMPLES:
            overlay = result.overlay(frame)
            reference = frame.copy()
            for label in np.unique(gt):
                if label:
                    contours, _ = cv2.findContours((gt == label).astype(np.uint8),
                                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(reference, contours, -1, (0, 200, 255), 1)
            if not cv2.imwrite(str(out / name), np.hstack([reference, overlay])):
                raise OSError(f"Cannot write overlay for {name}")
        if i % 20 == 0 or i == len(names):
            print(f"{split} {i}/{len(names)}", flush=True)
    images = pd.DataFrame(rows)
    particles = pd.concat(tables, ignore_index=True) if tables else table
    fields = ["filename", "gt_id", "particle_id", "mask_iou"]
    fields += [prefix + s for s in SIZES for prefix in ("gt_", "pred_", "error_")]
    pairs = pd.DataFrame(errors, columns=fields)
    metrics = summarize(images, pairs)
    if metrics["predictions"] != len(particles) or metrics["TP"] != len(pairs):
        raise ValueError("Inconsistent match or measurement count")
    images.to_csv(out / "images.csv", index=False)
    particles.to_csv(out / "particles.csv", index=False)
    pairs.to_csv(out / "matches.csv", index=False)
    return metrics


def run(split="val", out=None, weights=None, device=None):
    if split not in ("val", "test"):
        raise ValueError("Use val or test")
    weights = Path(weights) if weights else get_private_path("weights", "best.pt")
    datasets = get_private_path("Datasets")
    names = read_splits(datasets)[split]
    folder = (Path(out) if out else get_private_path("experiments", "module9")) / split
    model = ParticleModel(weights, device)
    report = dict(split=split, checkpoint_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                  settings=SETTINGS.copy(), match_rule="IoU > 0.5")
    report.update(evaluate(model, datasets / "raw" / "EMPS", names, folder, split, SETTINGS))
    (folder / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--device", default=None)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
