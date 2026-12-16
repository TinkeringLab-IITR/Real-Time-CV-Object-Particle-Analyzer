"""Paired, reproducible single-object trials. No physical data is bundled."""
import csv
import json
import platform
from itertools import product
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from vision import board, corners, rectify, analyze

SIZES = [(40+4*i, 18+2*i) for i in range(10)]


def scene(index=4, angle=30, lighting=1, pose=1, demo=False):
    frame = board()
    if demo:
        cv.rectangle(frame, (210, 210), (450, 330), (25, 40, 70), -1)
        for x, y, r in [(300, 520, 43), (510, 480, 25), (670, 550, 55)]:
            cv.circle(frame, (x, y), r, (40, 55, 20), -1)
        cv.fillConvexPoly(frame, np.int32(cv.boxPoints(((705, 300), (230, 95), 25))), (60, 30, 15))
    else:
        box = cv.boxPoints(((520, 480), tuple(4*v for v in SIZES[index]), angle))
        cv.fillConvexPoly(frame, np.rint(box).astype(np.int32), (35, 35, 35))
    if lighting:
        ramp = np.linspace(0.65 if lighting == 1 else 0.42, 1, 1040, dtype=np.float32)
        frame = (frame*ramp[None, :, None]).astype(np.uint8)
    src = np.float32([[0, 0], [1040, 0], [1040, 800], [0, 800]])
    dst = np.float32([[176, 70], [900, 100], [1050, 820], [40, 790]]) if pose else src+30
    return cv.warpPerspective(frame, cv.getPerspectiveTransform(src, dst), (1100, 860),
                              borderValue=(210, 210, 210))


def stress_trials():
    """A second distribution with jitter, varied locations, noise and blur."""
    rng = np.random.default_rng(20261214)
    src = np.float32([[0,0], [1040,0], [1040,800], [0,800]])
    for i in range(100):
        page = board()
        dims = (rng.uniform(37, 64), rng.uniform(14, 32))
        centre = (rng.uniform(290,750), rng.uniform(290,510))
        box = cv.boxPoints((centre, tuple(4*x for x in dims), rng.uniform(-90,90)))
        cv.fillConvexPoly(page, np.rint(box).astype(np.int32), (45,45,45))
        dst = np.float32([[145,70],[940,80],[1010,815],[72,805]])
        dst += rng.uniform(-35,35,(4,2)).astype(np.float32)
        frame = cv.warpPerspective(page, cv.getPerspectiveTransform(src, dst), (1100,900),
                                   borderValue=(220,220,220))
        field = np.linspace(rng.uniform(.5,.95),1,1100,dtype=np.float32)
        noise = rng.normal(0,4,(900,1100)).astype(np.float32)
        frame = np.clip(frame*field[None,:,None]+noise[:,:,None],0,255).astype(np.uint8)
        yield f"stress_{i}", cv.GaussianBlur(frame,(3,3),.7), dims


def trials(manifest=None):
    if manifest is None:
        for i, a, l, p in product(range(10), (0, 30, 65), range(3), range(2)):
            yield f"obj{i}_deg{a}_light{l}_pose{p}", scene(i, a, l, p), SIZES[i]
    else:
        with Path(manifest).open(encoding="utf-8-sig", newline="") as stream:
            seen = set()
            for row in csv.DictReader(stream):
                path = (Path(manifest).parent / row["image"]).resolve()
                if path in seen:
                    raise ValueError("Duplicate input photo")
                seen.add(path)
                truth = sorted([float(row["long_mm"]), float(row["short_mm"])], reverse=True)
                if not np.isfinite(truth).all() or min(truth) <= 0:
                    raise ValueError("Invalid ground truth")
                frame = cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_COLOR)
                if frame is None:
                    raise ValueError("Unreadable image")
                yield row["image"], frame, truth


def measure(frame, corrected, balanced=False):
    quad = corners(frame)
    if corrected:
        roi = rectify(frame, quad)
        scale = 0.25
    else:
        # Measure in the source plane using only the top edge as a scale reference.
        scale = 200 / np.linalg.norm(quad[1]-quad[0])
        mask = np.zeros(frame.shape[:2], np.uint8)
        cv.fillConvexPoly(mask, np.int32(quad), 255)
        roi = cv.copyTo(frame, mask)
        roi = cv.bitwise_or(roi, cv.cvtColor(cv.bitwise_not(mask), cv.COLOR_GRAY2BGR))
        x, y, w, h = cv.boundingRect(quad)
        roi = roi[y:y+h, x:x+w]
    shapes, _ = analyze(roi, mode="Balanced" if balanced else "Otsu", factor=scale)
    if len(shapes) != 1 or shapes[0].reason:
        raise ValueError("Expected one isolated rectangle")
    return shapes[0].sides


def metrics(rows):
    hits = [r for r in rows if not r["failure"]]
    ms = [r["ms"] for r in rows]
    out = dict(attempts=len(rows), accepted=len(hits), acceptance_pct=100*len(hits)/len(rows),
               mean_ms=float(np.mean(ms)), p95_ms=float(np.percentile(ms, 95)),
               processing_fps=1000/float(np.mean(ms)))
    if hits:
        truth = np.array([[r["long_mm"], r["short_mm"]] for r in hits])
        delta = np.array([[r["est_long"], r["est_short"]] for r in hits])-truth
        out.update(mae_mm=float(np.mean(abs(delta))), rmse_mm=float(np.sqrt(np.mean(delta**2))),
                   mape_pct=float(100*np.mean(abs(delta)/truth)))
    return out


def run(folder, manifest=None, stress=False):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    groups = {"single_scale": [], "rectified": [], "balanced": []}
    for index, (name, image, truth) in enumerate(stress_trials() if stress else trials(manifest)):
        for method in list(groups)[::(-1 if index % 2 else 1)]:
            start = perf_counter()
            failure = ""
            try:
                long, short = measure(image, method != "single_scale", method == "balanced")
            except (ValueError, cv.error) as exc:
                long = short = None
                failure = str(exc)
            groups[method].append(dict(sample=name, method=method, long_mm=truth[0],
                                       short_mm=truth[1], est_long=long, est_short=short,
                                       failure=failure, ms=1000*(perf_counter()-start)))
    if not groups["rectified"]:
        raise ValueError("No trials supplied")
    with (folder/"trials.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=groups["rectified"][0])
        writer.writeheader()
        for rows in groups.values():
            writer.writerows(rows)
    report = {k: metrics(v) for k, v in groups.items()}
    report.update(dataset="stress" if stress else "user manifest" if manifest else "synthetic", opencv=cv.__version__,
                  numpy=np.__version__, python=platform.python_version(), threads=cv.getNumThreads())
    paired = [pair for pair in zip(*groups.values()) if all(not r["failure"] for r in pair)]
    if paired:
        report["paired"] = {k: metrics(list(rows)) for k, rows in zip(groups, zip(*paired))}
    (folder/"summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    for stress in (False, True):
        folder = "results/stress" if stress else "results/synthetic"
        report = run(folder, stress=stress)
        print(json.dumps(report, indent=2))
        if report["balanced"]["acceptance_pct"] < 90 or report["balanced"]["mae_mm"] > 1:
            raise SystemExit("Synthetic regression threshold exceeded")
