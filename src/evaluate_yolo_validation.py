import argparse
import json
import math
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from src.yolo_inference import predict_instances
from src.validation_review import held_out_thresholds, paired_comparison

CONFIDENCES = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70)
SIZE_PERCENTILES = (10, 50, 90)
MATCH_IOU = 0.5
NMS_IOU = 0.7
MAX_DET = 600
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def directory_ids(directory):
    paths = [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    ids = {p.stem for p in paths}
    if len(ids) != len(paths):
        raise ValueError(f"Duplicate image IDs in {directory}")
    return ids


def csv_ids(path):
    values = [v.strip() for v in path.read_text(encoding="utf-8-sig").splitlines() if v.strip()]
    if len(values) != len(set(values)):
        raise ValueError(f"Duplicate published IDs in {path}")
    return set(values)


def validation_ids(source, dataset, manifest_path=None):
    train = directory_ids(dataset / "images" / "train")
    val = directory_ids(dataset / "images" / "val")
    test = directory_ids(dataset / "images" / "test")
    published_train = csv_ids(source / "train.csv")
    published_test = csv_ids(source / "test.csv")
    if len(val) != 55 or len(train) != 311 or len(test) != 83:
        raise ValueError("Unexpected converted split counts; verify the frozen split")
    if train & val or val & test or train & test:
        raise ValueError("Converted splits overlap")
    if (train | val) != published_train or val & published_test or not test <= published_test:
        raise ValueError("Validation must come only from the published training split")
    if manifest_path is None:
        manifest_path = Path(__file__).resolve().parents[1] / "docs" / "EMPS_YOLO_DATASET_SUMMARY.json"
    manifest = json.loads(manifest_path.read_bytes())
    for split, current in (("train", train), ("val", val), ("test", test)):
        recorded = manifest["splits"][split]
        if len(recorded) != len(current) or set(recorded) != current:
            raise ValueError(f"{split} IDs differ from the committed conversion summary")
    prior = set(manifest["previous_development_ids"]) | set(manifest["previous_holdout_ids"])
    if (len(prior) != 16 or test & prior or (test | prior) != published_test
            or published_train & published_test):
        raise ValueError("Previously examined IDs or published splits differ")
    return sorted(val)


def mean_or_none(values):
    return float(np.mean(values)) if len(values) else None


def distribution_errors(reference, predicted):
    if not len(reference) or not len(predicted):
        return [None] * len(SIZE_PERCENTILES)
    true = np.percentile(reference, SIZE_PERCENTILES)
    pred = np.percentile(predicted, SIZE_PERCENTILES)
    return [float(abs(a-b) / a * 100) if a > 0 else None for a, b in zip(true, pred)]


def match_row(predictions, candidates, areas, threshold, match):
    selected = [i for i, s in enumerate(predictions.scores) if s >= threshold]
    graph = {i: candidates[i] for i in selected}
    matches = match(graph)
    strict = match({i: [(rid, score) for rid, score in edges if score >= 0.75]
                    for i, edges in graph.items()})
    refs = {rid: math.sqrt(4 * a / math.pi) for rid, a in areas.items()}
    pred = {i: predictions.instances[i].diameter for i in selected}
    tp, fp, fn = len(matches), len(pred) - len(matches), len(refs) - len(matches)
    errors_px = [abs(pred[i] - refs[rid]) for i, rid, _ in matches]
    errors_pct = [100 * abs(pred[i] - refs[rid]) / refs[rid] for i, rid, _ in matches]
    d10, d50, d90 = distribution_errors(list(refs.values()), list(pred.values()))
    return {
        "confidence": threshold, "reference_count": len(refs), "detected_count": len(pred),
        "tp": tp, "fp": fp, "fn": fn, "tp75": len(strict),
        "count_abs_error": abs(len(pred) - len(refs)),
        "count_signed_error": len(pred) - len(refs),
        "empty_predictions_discarded": sum(s >= threshold for s in predictions.empty_scores),
        "matched_iou_sum": sum(score for _, _, score in matches),
        "matched_diameter_error_px_sum": sum(errors_px),
        "diameter_bias_sum": sum(pred[i] - refs[rid] for i, rid, _ in matches),
        "matched_diameter_error_pct_sum": sum(errors_pct),
        "d10_error_pct": d10, "d50_error_pct": d50, "d90_error_pct": d90
    }


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["model"], row["imgsz"], row["confidence"])].append(row)
    output = []
    for (model, imgsz, conf), subset in groups.items():
        tp, fp, fn = (sum(r[key] for r in subset) for key in ("tp", "fp", "fn"))
        count = len(subset)
        n_reference = sum(r["reference_count"] for r in subset)
        image_f1 = [
            200 * r["tp"] / (2*r["tp"] + r["fp"] + r["fn"])
            for r in subset if 2*r["tp"] + r["fp"] + r["fn"]
        ]
        row = dict(
            model=model, imgsz=imgsz, confidence=conf, images=count, tp=tp, fp=fp, fn=fn,
            precision_pct=100*tp/(tp+fp) if tp+fp else None,
            recall_pct=100*tp/(tp+fn) if tp+fn else None,
            f1_pct=200*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
            macro_f1_pct=mean_or_none(image_f1),
            f1_75_pct=(200 * sum(r["tp75"] for r in subset) / (2*tp+fp+fn)
                       if 2*tp+fp+fn else None),
            diameter_bias_px=(sum(r["diameter_bias_sum"] for r in subset)/tp if tp else None),
            worst_image_count_error=max(r["count_abs_error"] for r in subset),
            mean_matched_iou=sum(r["matched_iou_sum"] for r in subset)/tp if tp else None,
            count_mae=sum(r["count_abs_error"] for r in subset)/count,
            count_bias_pct=100*sum(r["count_signed_error"] for r in subset)/n_reference if n_reference else None,
            matched_diameter_mae_px=sum(r["matched_diameter_error_px_sum"] for r in subset)/tp if tp else None,
            matched_diameter_mape_pct=sum(r["matched_diameter_error_pct_sum"] for r in subset)/tp if tp else None,
            empty_predictions_discarded=sum(r["empty_predictions_discarded"] for r in subset),
            mean_prediction_ms=mean_or_none([r["prediction_ms"] for r in subset if r["prediction_ms"] is not None]),
        )
        for metric in ("d10_error_pct", "d50_error_pct", "d90_error_pct"):
            valid = [r[metric] for r in subset if r[metric] is not None]
            row[metric] = mean_or_none(valid)
            row[metric + "_images"] = len(valid)
        output.append(row)
    return sorted(output, key=lambda r: (
        -(r["f1_pct"] if r["f1_pct"] is not None else -1),
        r["count_mae"], r["matched_diameter_mae_px"] if r["matched_diameter_mae_px"] is not None else math.inf,
        r["model"], r["imgsz"], r["confidence"]
    ))


def run(args):
    import cv2
    import torch
    import ultralytics
    from ultralytics import YOLO
    from src.real_benchmark import (
        read_image, read_reference, reference_areas, mask_candidates,
        maximum_matching, sha256, write_csv
    )
    ids = validation_ids(args.source, args.dataset)
    reference_paths = [args.source / "segmaps" / f"{image_id}.png" for image_id in ids]
    total_reference = sum(len(reference_areas(read_reference(path))) for path in reference_paths)
    if total_reference != 1346:
        raise ValueError(f"Expected 1346 validation instances, found {total_reference}")
    if len(set(args.models)) != len(args.models) or len(set(args.sizes)) != len(args.sizes):
        raise ValueError("Duplicate model or image size")
    if min(args.sizes) <= 0:
        raise ValueError("Invalid input resolution")
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    model_info = []
    rows = []
    details = []
    for name in args.models:
        weights = args.runs / name / "weights" / "best.pt"
        if not weights.is_file():
            raise FileNotFoundError(weights)
        model_info.append({"name": name, "sha256": sha256(weights)})
        for size in args.sizes:
            print(f"\n{name} | {size}px", flush=True)
            model = YOLO(str(weights))
            for count, image_id in enumerate(ids, 1):
                image = read_image(args.source / "images" / f"{image_id}.png")
                labels = read_reference(args.source / "segmaps" / f"{image_id}.png")
                if labels.shape != image.shape[:2]:
                    raise ValueError(f"Original mask mismatch: {image_id}")
                start = time.perf_counter()
                predictions = predict_instances(
                    model, image, imgsz=size, conf=min(CONFIDENCES),
                    iou=NMS_IOU, max_det=MAX_DET, device=args.device
                )
                elapsed = (time.perf_counter() - start) * 1000
                areas = reference_areas(labels)
                edges = mask_candidates(predictions.instances, labels, areas, MATCH_IOU)
                for i, (mask, confidence) in enumerate(zip(predictions.instances, predictions.scores)):
                    details.append(dict(model=name, imgsz=size, image_id=image_id,
                                        prediction_id=i+1, confidence=confidence, area_px2=mask.area,
                                        diameter_px=mask.diameter, centroid_x=mask.centroid[0],
                                        centroid_y=mask.centroid[1], candidate_edges=json.dumps(edges[i])))
                for conf in CONFIDENCES:
                    row = match_row(predictions, edges, areas, conf, maximum_matching)
                    rows.append(dict(model=name, imgsz=size, image_id=image_id,
                                     prediction_ms=elapsed if count > 1 else None, **row))
                if count % 10 == 0 or count == len(ids):
                    print(f"  {count}/{len(ids)} images", flush=True)
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    leaderboard = summarize(rows)
    write_csv(root / "per_image.csv", rows)
    write_csv(root / "leaderboard.csv", leaderboard)
    if details:
        write_csv(root / "detections.csv", details)
    folds = held_out_thresholds(rows)
    comparison = summarize(folds)
    write_csv(root / "threshold_folds.csv", folds)
    write_csv(root / "model_comparison.csv", comparison)
    paired = paired_comparison(folds)
    if paired:
        write_csv(root / "paired_differences.csv", paired)
    manifest = {
        "purpose": "Model and confidence selection on validation; final test untouched",
        "dataset": "EMPS published training split, frozen 55-image validation subset",
        "image_ids": ids, "reference_instances": total_reference,
        "models": model_info, "sizes": args.sizes, "confidence_candidates": CONFIDENCES,
        "iou_matching_threshold": MATCH_IOU, "nms_iou": NMS_IOU, "max_det": MAX_DET,
        "retina_masks": True, "device": args.device,
        "latency": "Predict + extraction at minimum confidence; excludes read and first image; same value for each threshold",
        "selection_order": "F1 ordering for display only. Inspect size errors, strict F1, count and speed together.",
        "threshold_folds": "Leave each image out of threshold selection, maximize pooled F1 on other images. Break ties by lower count MAE then proximity to 0.25 then lower confidence.",
        "strict_iou": 0.75,
        "sensitivity": "2000 paired image resamples, seed 42, fixed fold predictions. Descriptive only.",
        "image_hashes": {i: sha256(args.source / "images" / f"{i}.png") for i in ids},
        "empty_masks": "Excluded as unmeasurable; reported separately",
        "opencv": cv2.__version__, "ultralytics": ultralytics.__version__, "torch": torch.__version__,
        "reference_hashes": {i: sha256(p) for i,p in zip(ids, reference_paths)}
    }
    (root / "protocol.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\nBEST CONFIGURATION PER MODEL AND RESOLUTION")
    seen = set()
    for r in leaderboard:
        key = (r["model"], r["imgsz"])
        if key in seen:
            continue
        seen.add(key)
        def f(k):
            return "N/A" if r[k] is None else f"{r[k]:.3f}"
        print(f'{r["model"]} | {r["imgsz"]} | conf={r["confidence"]:.2f} | '
              f'F1={f("f1_pct")}% | IoU={f("mean_matched_iou")} | '
              f'count MAE={f("count_mae")} | diameter MAE={f("matched_diameter_mae_px")}px | '
              f'D50 error={f("d50_error_pct")}% | predict={f("mean_prediction_ms")}ms')
    print("\nMODEL COMPARISON - threshold selected on the other 54 images")
    for r in comparison:
        def fmt(k):
            return "N/A" if r[k] is None else f"{r[k]:.3f}"
        print(f'{r["model"]} {r["imgsz"]} | F1={fmt("f1_pct")}% | macro={fmt("macro_f1_pct")}% | '
              f'F1@75={fmt("f1_75_pct")}% | count MAE={fmt("count_mae")} | '
              f'diameter MAE={fmt("matched_diameter_mae_px")}px | D50 error={fmt("d50_error_pct")}% '
              f'({r["d50_error_pct_images"]}/{r["images"]})')
    from zipfile import ZipFile, ZIP_DEFLATED
    archive = root.parent / (root.name + "_summary.zip")
    with ZipFile(archive, "x", compression=ZIP_DEFLATED) as bundle:
        for report in sorted(root.iterdir()):
            if report.suffix in (".csv", ".json"):
                bundle.write(report, arcname=report.name)
    print(f"Results: {root}")
    print(f"Shareable summary: {archive}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--models", nargs="+", default=["emps_yolov8n", "emps_yolov8s"])
    parser.add_argument("--sizes", nargs="+", type=int, default=[640, 960])
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    if args.output is None:
        args.output = args.runs / ("raw_validation_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    run(args)


if __name__ == "__main__":
    main()
