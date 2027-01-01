import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from src.audit_worker import PROJECTS, ROOT, read_predictions, weights_path
from src.instance_masks import InstanceMask

COLORS = {"Matched": (23, 220, 148), "Extra": (255, 176, 21),
          "Missed": (255, 66, 89), "Prediction": (40, 198, 255)}


def validation_list():
    path = ROOT / "docs/EMPS_YOLO_DATASET_SUMMARY.json"
    splits = json.loads(path.read_bytes())["splits"]
    ids = set(splits["val"])
    if len(ids) != 55 or ids.intersection(splits["train"] + splits["test"]):
        raise ValueError("Check the frozen EMPS validation split")
    demos = ["f3b36fb2ab", "03a1d18cc6", "ed3a3cb76b", "406975041a"]
    return [i for i in demos if i in ids] + sorted(ids.difference(demos))


def run_model(image):
    default = PROJECTS / "particle-yolo-env" / (
        "Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    python = Path(os.getenv("PARTICLELENS_PYTHON") or default)
    for path in (python, weights_path()):
        if not path.is_file():
            raise FileNotFoundError(f"Missing local file {path}")
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "input.npy"
        output = Path(folder) / "predictions.npz"
        np.save(source, image, allow_pickle=False)
        proc = subprocess.run(
            [str(python), "-m", "src.audit_worker", str(source), str(output)],
            cwd=ROOT, capture_output=True, timeout=180
        )
        if proc.returncode:
            raise RuntimeError(proc.stderr.decode(errors="replace")[-1000:]
                               or "YOLO process failed")
        return read_predictions(output, image.shape)


def pair_selected(selected, edges):
    from src.real_benchmark import maximum_matching
    return {i: (rid, overlap) for i, rid, overlap in
            maximum_matching({i: edges[i] for i in selected})}


def reference_masks(labels):
    y, x = np.nonzero(labels)
    ids = labels[y, x]
    order = np.argsort(ids, kind="stable")
    result = {}
    for group in np.split(order, np.flatnonzero(np.diff(ids[order])) + 1):
        if group.size:
            xx, yy = x[group], y[group]
            left, top = int(xx.min()), int(yy.min())
            pixels = np.zeros((int(yy.max())-top+1, int(xx.max())-left+1), dtype=bool)
            pixels[yy-top, xx-left] = True
            result[int(ids[group[0]])] = InstanceMask(left, top, pixels)
    return result


def audit(predictions, threshold, labels=None):
    if not 0.05 <= threshold <= 1:
        raise ValueError("Threshold must be between 0.05 and 1")
    if len(predictions.instances) != len(predictions.scores):
        raise ValueError("Missing prediction scores")
    selected = [i for i, score in enumerate(predictions.scores) if score >= threshold]
    pairs, references = {}, {}
    if labels is not None:
        from src.real_benchmark import mask_candidates, reference_areas
        if labels.ndim != 2 or labels.dtype.kind not in "ui" or np.any(labels < 0):
            raise ValueError("Expected an integer reference map")
        areas = reference_areas(labels)
        edges = mask_candidates(predictions.instances, labels, areas, 0.5)
        pairs = pair_selected(selected, edges)
        references = reference_masks(labels)
    rows = []
    for i in selected:
        rid, overlap = pairs.get(i, (None, None))
        status = "Prediction" if labels is None else ("Matched" if rid is not None else "Extra")
        rows.append((status, i+1, rid, predictions.scores[i], overlap,
                     predictions.instances[i], references.get(rid)))
    matched = {rid for rid, _ in pairs.values()}
    for rid, ref in references.items():
        if rid not in matched:
            rows.append(("Missed", None, rid, None, None, None, ref))
    return rows


def overlay(rgb, rows, errors_only=False):
    result = Image.fromarray(rgb).convert("RGB")
    for kind, color in COLORS.items():
        if errors_only and kind == "Matched":
            continue
        for status, _, _, _, _, pred, ref in rows:
            if kind != status:
                continue
            obj = pred if pred is not None else ref
            pixels = np.pad(obj.pixels.astype("uint8") * 255, 1)
            mask = Image.fromarray(pixels)
            edge = pixels - np.asarray(mask.filter(ImageFilter.MinFilter(3)))
            alpha = np.maximum(edge, (pixels // 3)).astype("uint8")
            result.paste(color, (obj.x-1, obj.y-1, obj.x+mask.width-1,
                                 obj.y+mask.height-1), Image.fromarray(alpha))
    return result
