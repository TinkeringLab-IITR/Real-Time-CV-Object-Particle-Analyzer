"""Shared helpers for the PolyS particle-size notebooks and the Streamlit app."""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT / "data" / "polys"            # COCO file_name paths are relative to this
PROCESSED = PROJECT / "data" / "processed"

# Stage 2 defaults, tuned on validation images (notebooks/02_preprocessing.ipynb)
DEV_THRESHOLD = 0.25    # min |image / background - 1| to count as "not background"
SHARP_THRESHOLD = 30.0   # min median edge gradient along an object's outline
MIN_AREA = 400           # px; smaller blobs are specks

# Stage 3 defaults (notebooks/03_opencv_detection.ipynb)
PEAK_RATIO = 0.7         # watershed seeds: distance-transform peaks above this share of the blob's max
MIN_CIRCULARITY = 0.8    # 4πA/P²; 1 = perfect circle
UM_PER_PX = 0.796        # fitted on train folders in notebook 03 (data/processed/calibration.json)


# ---------- data loading ----------

def load_index():
    """Image table from notebook 01 (path, size_um, wt_pct, n_ann, split)."""
    return pd.read_csv(PROCESSED / "image_index.csv")


def load_annotations():
    """COCO annotations grouped by image id."""
    coco = json.loads((DATA_ROOT / "PolyS.json").read_text())
    by_img = {}
    for a in coco["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    return by_img


def read_gray(file_name):
    return cv2.imread(str(DATA_ROOT / file_name), cv2.IMREAD_GRAYSCALE)


def ann_mask(ann, h, w):
    """Binary mask for one COCO annotation (polygon or RLE)."""
    from pycocotools import mask as mask_utils
    seg = ann["segmentation"]
    if isinstance(seg, list):
        rle = mask_utils.merge(mask_utils.frPyObjects(seg, h, w))
    elif isinstance(seg["counts"], list):
        rle = mask_utils.frPyObjects(seg, h, w)
    else:
        rle = seg
    return mask_utils.decode(rle).astype(bool)


def gt_mask(row, anns_by_img):
    """Union of all annotation masks for one image row."""
    m = np.zeros((row.height, row.width), bool)
    for a in anns_by_img.get(row.id, []):
        m |= ann_mask(a, row.height, row.width)
    return m


# ---------- preprocessing ----------

def folder_background(file_names, n=40, seed=0):
    """Median of n frames from one run: beads move, the background stays."""
    rng = np.random.default_rng(seed)
    pick = rng.choice(list(file_names), size=min(n, len(file_names)), replace=False)
    return np.median(np.stack([read_gray(f) for f in pick]), axis=0).astype(np.float32)


def single_image_background(img, k=151):
    """Fallback when only one image is available: very large median blur."""
    return cv2.medianBlur(img, k).astype(np.float32)


def deviation_map(img, bg, blur=5):
    """How far each pixel is from the background, as a fraction (0 = background)."""
    d = np.abs(img.astype(np.float32) / np.maximum(bg, 1) - 1)
    return cv2.GaussianBlur(d, (blur, blur), 0)


def gradient_map(img):
    """Edge strength; sharp (in-focus) bead outlines give high values."""
    g = cv2.GaussianBlur(img.astype(np.float32), (3, 3), 0)
    return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def candidate_objects(img, bg, dev_th=DEV_THRESHOLD, min_area=MIN_AREA):
    """Blobs that differ from the background, each with a sharpness score.

    Returns a list of (contour, sharpness)."""
    m = (deviation_map(img, bg) > dev_th).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    gm = cv2.dilate(gradient_map(img), np.ones((9, 9), np.uint8))   # strongest edge near the outline
    out = []
    for c in cnts:
        if cv2.contourArea(c) < min_area:
            continue
        pts = c[:, 0]
        out.append((c, float(np.median(gm[pts[:, 1], pts[:, 0]]))))
    return out


def objects_mask(objs, shape, sharp_th=SHARP_THRESHOLD):
    """Filled mask of the objects sharp enough to keep."""
    m = np.zeros(shape, np.uint8)
    cv2.drawContours(m, [c for c, s in objs if s >= sharp_th], -1, 1, -1)
    return m > 0


def preprocess(img, bg, dev_th=DEV_THRESHOLD, sharp_th=SHARP_THRESHOLD):
    """Image + background -> mask of sharp particles (stage 2 pipeline)."""
    return objects_mask(candidate_objects(img, bg, dev_th), img.shape, sharp_th)


# ---------- frame normalisation (camera exposure / noise) ----------

def estimate_noise(img):
    """Gaussian noise sigma of a grayscale image (Immerkær 1996), fast enough per video frame."""
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    r = np.abs(cv2.filter2D(img.astype(np.float32), -1, k))[1:-1, 1:-1]
    return float(np.sqrt(np.pi / 2) * r.mean() / 6)


def intensity_reference(imgs):
    """Average intensity statistics of the training images; the target for normalise()."""
    hist = np.zeros(256)
    p = []
    for im in imgs:
        hist += np.bincount(im.ravel(), minlength=256)
        p.append(np.percentile(im, [1, 25, 50, 75, 99]).tolist() + [im.mean(), im.std(), estimate_noise(im)])
    p = [float(v) for v in np.mean(p, axis=0)]
    return dict(p1=p[0], p25=p[1], p50=p[2], p75=p[3], p99=p[4], mean=p[5], std=p[6], noise=p[7],
                cdf=(np.cumsum(hist) / hist.sum()).tolist())


def normalise(img, ref, method="none"):
    """Map a frame's brightness/contrast onto the training images' (ref from intensity_reference).

    meanstd: match mean and standard deviation; pct: match 1st/99th percentiles;
    hist: match the full histogram; bg: match the median and interquartile range, which the
    background dominates, so the number of beads in view barely moves them. All are one 256-entry lookup table, so cheap per frame."""
    if method == "none":
        return img
    x = np.arange(256, dtype=np.float32)
    if method == "meanstd":
        lut = (x - img.mean()) / max(img.std(), 1e-3) * ref["std"] + ref["mean"]
    elif method == "pct":
        lo, hi = np.percentile(img, [1, 99])
        lut = (x - lo) / max(hi - lo, 1e-3) * (ref["p99"] - ref["p1"]) + ref["p1"]
    elif method == "bg":
        q25, q50, q75 = np.percentile(img, [25, 50, 75])
        lut = (x - q50) / max(q75 - q25, 1e-3) * (ref["p75"] - ref["p25"]) + ref["p50"]
    elif method == "hist":
        cdf = np.cumsum(np.bincount(img.ravel(), minlength=256)) / img.size
        lut = np.interp(cdf, ref["cdf"], x)
    else:
        raise ValueError(method)
    return cv2.LUT(img, np.clip(lut, 0, 255).astype(np.uint8))


def denoise(img, ref, method="none", factor=1.5):
    """Smooth only frames clearly noisier than the training images."""
    s = estimate_noise(img)
    if method == "none" or s <= factor * ref["noise"] + 2:
        return img
    if method == "gauss":
        return cv2.GaussianBlur(img, (0, 0), min(0.12 * s, 3.0))
    if method == "nlmeans":
        return cv2.fastNlMeansDenoising(img, None, h=0.8 * s, templateWindowSize=5, searchWindowSize=15)
    raise ValueError(method)


# ---------- detection & measurement ----------

def fill_holes(mask):
    """Fill the inside of every outer contour."""
    m = mask.astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(m)
    cv2.drawContours(out, cnts, -1, 1, -1)
    return out


def split_touching(mask, peak_ratio=PEAK_RATIO):
    """Watershed on the distance transform: one label per bead, touching beads split."""
    m = mask.astype(np.uint8)
    if peak_ratio is None:
        return cv2.connectedComponents(m)[1]
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    n, lab = cv2.connectedComponents(m)
    markers = np.zeros(m.shape, np.int32)
    k = 2                                             # 1 is reserved for background
    for i in range(1, n):
        comp = lab == i
        seeds = (dist >= peak_ratio * dist[comp].max()) & comp
        ns, sl = cv2.connectedComponents(seeds.astype(np.uint8))
        for j in range(1, ns):
            markers[sl == j] = k
            k += 1
    markers[m == 0] = 1
    lab = cv2.watershed(cv2.cvtColor(m * 255, cv2.COLOR_GRAY2BGR), markers)
    lab[lab <= 1] = 0                                 # drop background and watershed lines
    return lab - 1 * (lab > 0)


def measure(labels, min_area=MIN_AREA):
    """One row per labelled object: size and shape measures, in pixels."""
    h, w = labels.shape
    rows, masks = [], []
    for i in np.unique(labels):
        if i == 0:
            continue
        m = (labels == i).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=cv2.contourArea)
        area, per = cv2.contourArea(c), cv2.arcLength(c, True)
        if area < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        (cx, cy), r = cv2.minEnclosingCircle(c)
        rows.append(dict(cx=cx, cy=cy, area_px=area,
                         eq_diam_px=2 * np.sqrt(area / np.pi),       # circle with the same area
                         circle_diam_px=2 * r,                        # smallest enclosing circle
                         circularity=4 * np.pi * area / per ** 2 if per else 0,
                         aspect_ratio=max(bw, bh) / max(min(bw, bh), 1),
                         touches_edge=edge_touching(m)))
        masks.append(m > 0)
    return pd.DataFrame(rows), masks


def detect(img, bg, um_per_px=UM_PER_PX, min_circ=MIN_CIRCULARITY, peak_ratio=PEAK_RATIO):
    """Full classic pipeline: preprocess -> fill -> split -> measure -> filter.

    Returns (table of kept beads with µm sizes, list of their masks)."""
    lab = split_touching(fill_holes(preprocess(img, bg)), peak_ratio)
    df, masks = measure(lab)
    if df.empty:
        return df, []
    keep = (df.circularity >= min_circ) & ~df.touches_edge
    df = df[keep].reset_index(drop=True)
    masks = [m for m, k in zip(masks, keep) if k]
    df["eq_diam_um"] = df.eq_diam_px * um_per_px
    return df, masks


EDGE_MARGIN = 5          # px; one rule for predictions and annotations (2 px still lost 36 val beads to mismatched outlines)


def edge_touching(mask, margin=EDGE_MARGIN):
    """True if the object comes within `margin` px of the image border (size not measurable)."""
    k = margin + 1
    return bool(mask[:k].any() or mask[-k:].any() or mask[:, :k].any() or mask[:, -k:].any())


def match_objects(pred_masks, gt_masks, iou_th=0.5):
    """Greedy one-to-one matching; returns list of (pred_index, gt_index, iou)."""
    pairs, used = [], set()
    for i, pm in enumerate(pred_masks):
        best, bj = 0.0, -1
        for j, g in enumerate(gt_masks):
            if j in used:
                continue
            inter = (pm & g).sum()
            if inter:
                iou = inter / (pm | g).sum()
                if iou > best:
                    best, bj = iou, j
        if best >= iou_th:
            used.add(bj)
            pairs.append((i, bj, best))
    return pairs


# ---------- YOLO ----------

YOLO_DIR = PROJECT / "data" / "yolo"


def build_yolo_dataset(index, anns_by_img, out=YOLO_DIR, splits=("train", "val", "test")):
    """Annotated images -> Ultralytics layout (images/<split>, labels/<split>), one class 'particle'.

    Images are hard links (no extra disk space). Unannotated images are skipped:
    they contain unlabelled beads and would teach the model that beads are background."""
    import os
    for split in splits:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    n = 0
    for r in index[index.annotated & index.split.isin(splits)].itertuples():
        stem = f"{r.folder}_{Path(r.file_name).stem}"
        dst = out / "images" / r.split / f"{stem}.png"
        if not dst.exists():
            os.link(DATA_ROOT / r.file_name, dst)
        lines = []
        for a in anns_by_img[r.id]:
            xy = np.array(a["segmentation"][0], float).reshape(-1, 2) / [r.width, r.height]
            lines.append("0 " + " ".join(f"{v:.5f}" for v in xy.clip(0, 1).ravel()))
        (out / "labels" / r.split / f"{stem}.txt").write_text("\n".join(lines))
        n += 1
    yaml = out / "polys.yaml"
    yaml.write_text(f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                    "names:\n  0: particle\n")
    return yaml, n


def yolo_masks(model, img, conf=0.25, imgsz=1024):
    """Run a YOLO-seg model on a grayscale image; full-resolution masks of all instances."""
    res = model.predict(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), conf=conf, imgsz=imgsz, verbose=False)[0]
    masks = []
    if res.masks is not None:
        for poly in res.masks.xy:
            if len(poly) < 3:
                continue
            m = np.zeros(img.shape, np.uint8)
            cv2.fillPoly(m, [poly.astype(np.int32)], 1)
            masks.append(m > 0)
    return masks


def yolo_polys(model, img, conf=0.01, imgsz=1024):
    """Raw YOLO output as (polygons, confidences), highest confidence first.

    Small to keep in memory, so one low-threshold run can be re-thresholded many times."""
    res = model.predict(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), conf=conf, imgsz=imgsz, verbose=False)[0]
    if res.masks is None:
        return [], np.zeros(0)
    keep = [i for i, p in enumerate(res.masks.xy) if len(p) >= 3]
    return [res.masks.xy[i] for i in keep], res.boxes.conf.cpu().numpy()[keep]


def polys_to_detections(polys, confs, shape, conf=0.25, um_per_px=UM_PER_PX, min_circ=0.0):
    """Same result as detect_yolo() at threshold `conf`, from cached yolo_polys() output."""
    lab = np.zeros(shape, np.int32)
    i = 0
    for p, c in zip(polys, confs):
        if c < conf:
            continue
        i += 1
        m = np.zeros(shape, np.uint8)
        cv2.fillPoly(m, [p.astype(np.int32)], 1)
        lab[(m > 0) & (lab == 0)] = i
    df, masks = measure(lab)
    if df.empty:
        return df, []
    keep = (df.circularity >= min_circ) & ~df.touches_edge
    df = df[keep].reset_index(drop=True)
    masks = [m for m, k in zip(masks, keep) if k]
    df["eq_diam_um"] = df.eq_diam_px * um_per_px
    return df, masks


def detect_yolo(model, img, um_per_px=UM_PER_PX, conf=0.25, min_circ=0.0):
    """YOLO version of detect(): same table and masks, edge-cut beads dropped."""
    lab = np.zeros(img.shape, np.int32)
    for i, m in enumerate(yolo_masks(model, img, conf), start=1):
        lab[m & (lab == 0)] = i
    df, masks = measure(lab)
    if df.empty:
        return df, []
    keep = (df.circularity >= min_circ) & ~df.touches_edge
    df = df[keep].reset_index(drop=True)
    masks = [m for m, k in zip(masks, keep) if k]
    df["eq_diam_um"] = df.eq_diam_px * um_per_px
    return df, masks


def object_scores(pred_masks_per_img, gt_masks_per_img, iou_th=0.5):
    """Object-level precision / recall / F1 over many images."""
    tp = npred = ngt = 0
    for pm, gm in zip(pred_masks_per_img, gt_masks_per_img):
        tp += len(match_objects(pm, gm, iou_th)); npred += len(pm); ngt += len(gm)
    p, r = tp / max(npred, 1), tp / max(ngt, 1)
    return dict(predicted=npred, annotated=ngt, matched=tp,
                precision=p, recall=r, F1=2 * p * r / max(p + r, 1e-9))


# ---------- scoring ----------

def mask_scores(pred, gt):
    """Pixel IoU, precision, recall of a predicted mask against ground truth."""
    tp = (pred & gt).sum()
    return dict(iou=tp / max((pred | gt).sum(), 1),
                precision=tp / max(pred.sum(), 1),
                recall=tp / max(gt.sum(), 1))
