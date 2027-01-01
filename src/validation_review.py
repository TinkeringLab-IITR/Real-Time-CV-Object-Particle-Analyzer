"""Image-level checks on a fixed set of validation predictions."""
from collections import defaultdict

import numpy as np


def image_folds(rows):
    groups = defaultdict(dict)
    for row in rows:
        key = (row["model"], row["imgsz"], row["confidence"])
        if row["image_id"] in groups[key]:
            raise ValueError("Duplicate per-image result")
        groups[key][row["image_id"]] = row
    if not groups:
        raise ValueError("No prediction rows")
    ids = sorted(next(iter(groups.values())))
    if len(ids) < 2 or any(sorted(g) != ids for g in groups.values()):
        raise ValueError("Each configuration needs the same images")
    return ids, groups


def held_out_thresholds(rows):
    """Fit a threshold on the other images, keeping the checkpoint fixed."""
    ids, groups = image_folds(rows)
    settings = defaultdict(list)
    for (model, size, conf), group in groups.items():
        values = np.array([[group[i][k] for k in ("tp", "fp", "fn", "count_abs_error")]
                           for i in ids], dtype=float)
        tp, fp, fn, count = (values.sum(axis=0) - values).T
        f1 = (2 * tp) / np.maximum(1, 2 * tp + fp + fn)
        settings[model, size].append((conf, f1, count, group))
    selected = []
    for options in settings.values():
        for j, image_id in enumerate(ids):
            best = min(options, key=lambda a: (-a[1][j], a[2][j], abs(a[0] - .25), a[0]))
            selected.append(dict(best[3][image_id], picked_confidence=best[0], confidence="fold"))
    return selected


def paired_comparison(rows, draws=2000, seed=42):
    """Paired resampling of fixed per-image results, a descriptive sensitivity check."""
    ids, groups = image_folds(rows)
    rng = np.random.default_rng(seed)
    ix = rng.integers(len(ids), size=(draws, len(ids)))
    scores = {}
    for (model, size, _), group in groups.items():
        data = np.array([[group[i][k] for k in ("tp","fp","fn","count_abs_error","tp75")]
                         for i in ids], dtype=float)
        def metrics(z):
            tp, fp, fn, count, tp75 = z.sum(axis=-2).T
            den = np.maximum(1, 2 * tp + fp + fn)
            return np.array([200 * tp / den, 200 * tp75 / den, count / z.shape[-2]])
        scores[f"{model}_{size}"] = (metrics(data), metrics(data[ix]))
    out = []
    for i, a in enumerate(sorted(scores)):
        for b in sorted(scores)[i+1:]:
            diffs = scores[a][1] - scores[b][1]
            for k, name in enumerate(("F1_points", "F1_75_points", "count_MAE")):
                lo, hi = np.percentile(diffs[k], [2.5, 97.5])
                out.append(dict(A=a, B=b, metric=name,
                                A_minus_B=float(scores[a][0][k] - scores[b][0][k]),
                                resample_p025=float(lo), resample_p975=float(hi)))
    return out
