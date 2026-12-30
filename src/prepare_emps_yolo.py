import argparse
import csv
import hashlib
import json
import random
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

SOURCE_URL = "https://github.com/by256/emps"
SEED = 42
PREVIOUS_DEVELOPMENT_IDS = (
    "ddffc403e3", "4d951b622f", "0384c4e782", "9246d32fe0",
    "22d5aab090", "c61a50a061", "60c63e2383", "f77a745ba2",
)
PREVIOUS_HOLDOUT_IDS = (
    "4e13b5c5f8", "5a25d179cc", "ffae2f363e", "e2d9d3d783",
    "40afb05b44", "516b2f0aa8", "c0fcfec15c", "a880175367",
)


def read_ids(path):
    ids = [line.strip() for line in path.read_text(
        encoding="utf-8-sig"
    ).splitlines() if line.strip()]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f"Empty or duplicate IDs in {path}")
    if not all(re.fullmatch(r"[0-9a-fA-F]{10}", value) for value in ids):
        raise ValueError(f"Unexpected ID format in {path}")
    return ids


def create_splits(train_ids, test_ids, val_fraction=0.15, seed=SEED):
    if not 0 < val_fraction < 1:
        raise ValueError("Validation fraction must be between 0 and 1.")
    if set(train_ids) & set(test_ids):
        raise ValueError("Published training and testing splits overlap.")
    excluded = set(PREVIOUS_DEVELOPMENT_IDS + PREVIOUS_HOLDOUT_IDS)
    if not excluded.issubset(test_ids):
        raise ValueError("Published test split lacks one or more previously evaluated IDs.")
    pool = list(train_ids)
    random.Random(seed).shuffle(pool)
    number_val = max(1, min(len(pool) - 1, round(len(pool) * val_fraction)))
    splits = {
        "train": pool[number_val:],
        "val": pool[:number_val],
        "test": [image_id for image_id in test_ids if image_id not in excluded],
    }
    if any(not ids for ids in splits.values()):
        raise ValueError("A resulting split is empty.")
    sets = [set(ids) for ids in splits.values()]
    if any(sets[i] & sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Generated splits overlap.")
    return splits


def read_reference(path):
    with Image.open(path) as image:
        labels = np.array(image)
    if labels.ndim == 3 and labels.shape[2] in (3, 4):
        if np.array_equal(labels[..., 0], labels[..., 1]) and np.array_equal(
            labels[..., 0], labels[..., 2]
        ):
            labels = labels[..., 0]
        else:
            raise ValueError(f"Unsupported nonidentical mask channels: {path}")
    if labels.ndim != 2 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"Expected a two-dimensional integer instance map: {path}")
    if np.any(labels < 0):
        raise ValueError(f"Negative instance IDs: {path}")
    return labels


def convert_instances(labels):
    import cv2

    height, width = labels.shape
    ids = np.unique(labels)
    ids = ids[ids != 0]
    rows = []
    ious = []
    skipped = 0
    disconnected = 0
    for instance_id in ids:
        yy, xx = np.nonzero(labels == instance_id)
        x1, x2 = int(xx.min()), int(xx.max()) + 1
        y1, y2 = int(yy.min()), int(yy.max()) + 1
        mask = np.ascontiguousarray(
            (labels[y1:y2, x1:x2] == instance_id).astype(np.uint8)
        )
        contours, _ = cv2.findContours(
            mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if len(contours) > 1:
            disconnected += 1
        valid = [
            c for c in contours if len(c) >= 3 and cv2.contourArea(c) > 0
        ]
        if not valid:
            skipped += 1
            continue
        contour = max(valid, key=cv2.contourArea)
        points = contour.reshape(-1, 2).astype(np.float64)
        points[:, 0] = (points[:, 0] + x1) / width
        points[:, 1] = (points[:, 1] + y1) / height
        if not np.all((points >= 0) & (points <= 1)):
            raise ValueError(f"Polygon coordinates out of bounds: {instance_id}")
        rows.append("0 " + " ".join(f"{v:.8f}" for v in points.ravel()))
        polygon_mask = np.zeros_like(mask)
        cv2.drawContours(polygon_mask, [contour], -1, 1, cv2.FILLED)
        intersection = np.count_nonzero((polygon_mask != 0) & (mask != 0))
        union = np.count_nonzero((polygon_mask != 0) | (mask != 0))
        ious.append(float(intersection / union))
    return rows, {
        "reference_instances": int(len(ids)),
        "converted_instances": len(rows),
        "skipped_degenerate": skipped,
        "disconnected_instances": disconnected,
        "polygon_iou_sum": float(sum(ious)),
        "min_polygon_iou": min(ious, default=None),
        "low_polygon_iou_count": sum(iou < 0.90 for iou in ious),
    }


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_revision(source):
    try:
        return subprocess.check_output(
            ["git", "-C", str(source), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL, timeout=10
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def prepare(source, destination, val_fraction=0.15, seed=SEED):
    source = source.resolve()
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(
            f"Destination exists: {destination}. Use a new output directory."
        )
    train_ids = read_ids(source / "train.csv")
    test_ids = read_ids(source / "test.csv")
    splits = create_splits(train_ids, test_ids, val_fraction, seed)
    destination.parent.mkdir(parents=True, exist_ok=True)

    manifest = []
    digest_splits = {}
    totals = {}
    with tempfile.TemporaryDirectory(
        prefix=destination.name + "-building-", dir=destination.parent
    ) as tmp:
        stage = Path(tmp) / "dataset"
        stage.mkdir()
        for split, ids in splits.items():
            image_dir = stage / "images" / split
            label_dir = stage / "labels" / split
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)
            print(f"Converting {split}: {len(ids)} images", flush=True)
            split_rows = []
            for index, image_id in enumerate(ids, 1):
                image_path = source / "images" / f"{image_id}.png"
                mask_path = source / "segmaps" / f"{image_id}.png"
                with Image.open(image_path) as image:
                    image_size = image.size
                labels = read_reference(mask_path)
                if image_size != (labels.shape[1], labels.shape[0]):
                    raise ValueError(f"Image and mask dimensions differ: {image_id}")
                polygons, stats = convert_instances(labels)
                digest = sha256(image_path)
                if digest in digest_splits and digest_splits[digest] != split:
                    raise ValueError(f"Identical image files occur across splits: {image_id}")
                digest_splits[digest] = split
                shutil.copy2(image_path, image_dir / image_path.name)
                (label_dir / f"{image_id}.txt").write_text(
                    "\n".join(polygons) + ("\n" if polygons else ""), encoding="utf-8"
                )
                row = {
                    "split": split,
                    "image_id": image_id,
                    "image_sha256": digest,
                    "reference_sha256": sha256(mask_path),
                    **stats,
                }
                manifest.append(row)
                split_rows.append(row)
                if index % 25 == 0 or index == len(ids):
                    print(f"  {index}/{len(ids)}", flush=True)
            total = {"images": len(ids)}
            for key in (
                "reference_instances", "converted_instances", "skipped_degenerate",
                "disconnected_instances", "low_polygon_iou_count",
            ):
                total[key] = sum(r[key] for r in split_rows)
            n = total["converted_instances"]
            total["mean_polygon_iou"] = (
                sum(r["polygon_iou_sum"] for r in split_rows) / n if n else None
            )
            if n == 0:
                raise ValueError(f"No valid polygon labels in {split}")
            totals[split] = total

        (stage / "data.yaml").write_text(
            f"path: {json.dumps(destination.as_posix(), ensure_ascii=False)}\n"
            "train: images/train\nval: images/val\ntest: images/test\n"
            "names:\n  0: particle\n",
            encoding="utf-8",
        )
        with (stage / "manifest.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(manifest[0]))
            writer.writeheader()
            writer.writerows(manifest)
        summary = {
            "source": SOURCE_URL,
            "source_revision": source_revision(source),
            "citation": "Yildirim and Cole (2021), DOI: 10.1021/acs.jcim.0c01455",
            "seed": seed,
            "validation_fraction": val_fraction,
            "published_train_count": len(train_ids),
            "published_test_count": len(test_ids),
            "previous_development_ids": list(PREVIOUS_DEVELOPMENT_IDS),
            "previous_holdout_ids": list(PREVIOUS_HOLDOUT_IDS),
            "splits": splits,
            "totals": totals,
            "conversion_limitations": (
                "One external polygon per integer instance ID. The largest valid "
                "external contour is retained for disconnected IDs; holes are filled; "
                "degenerate contours are omitted and counted. Polygon IoU is measured "
                "by rasterizing the selected contour in the original mask coordinate "
                "system, not by evaluating the model. The final benchmark must use "
                "the original integer masks, not these approximated polygon labels."
            ),
        }
        (stage / "dataset_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        if destination.exists():
            raise FileExistsError(f"Destination appeared during conversion: {destination}")
        stage.rename(destination)

    print("\nConversion summary:")
    for split, stats in totals.items():
        print(
            f"{split:5s} | images={stats['images']:3d} | "
            f"reference={stats['reference_instances']} | "
            f"converted={stats['converted_instances']} | "
            f"skipped={stats['skipped_degenerate']} | "
            f"disconnected={stats['disconnected_instances']} | "
            f"polygon IoU={stats['mean_polygon_iou']:.4f}"
        )
    print(f"\nDataset: {destination / 'data.yaml'}")
    print(f"Manifest: {destination / 'manifest.csv'}")


def self_test():
    labels = np.zeros((40, 50), dtype=np.uint16)
    labels[2:10, 3:14] = 257
    labels[14:25, 20:35] = 1024
    labels[18:21, 24:27] = 0
    labels[35, 35] = 2048
    labels[2:6, 40:45] = 4096
    labels[10:12, 42:44] = 4096
    polygons, stats = convert_instances(labels)
    assert stats["reference_instances"] == 4, stats
    assert stats["converted_instances"] == 3, stats
    assert stats["skipped_degenerate"] == 1, stats
    assert stats["disconnected_instances"] == 1, stats
    assert 0 < stats["min_polygon_iou"] < 1, stats
    for polygon in polygons:
        tokens = polygon.split()
        assert tokens[0] == "0" and len(tokens) >= 7 and len(tokens) % 2 == 1
        assert all(0 <= float(x) <= 1 for x in tokens[1:])
    print("Synthetic 16-bit instance conversion test passed.")


def main():
    parser = argparse.ArgumentParser(description="Convert EMPS instance maps to YOLO polygons.")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.source or not args.output:
        parser.error("--source and --output are required unless using --self-test.")
    prepare(args.source, args.output, args.val_fraction, args.seed)


if __name__ == "__main__":
    main()
