"""Convert EMPS instance masks to single-class YOLO segmentation annotations."""

import csv
import shutil
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import cv2
import numpy as np
from PIL import Image


def read_splits(datasets):
    """Reuse Module 6 membership and verify it against the EMPS manifests."""
    root = Path(datasets)
    raw = root / "raw" / "EMPS"
    splits = {}
    for split, size in {"train": 293, "val": 73, "test": 99}.items():
        lines = (root / "splits" / f"{split}.txt").read_text(encoding="utf-8")
        names = [s.strip() for s in lines.splitlines() if s.strip()]
        if len(names) != size or len(set(names)) != size:
            raise ValueError(f"Expected {size} unique images in {split}.txt")
        splits[split] = names

    def official(split):
        lines = (raw / f"{split}.csv").read_text(encoding="utf-8-sig")
        return {Path(x.strip()).stem + ".png" for x in lines.splitlines() if x.strip()}

    train, val, test = map(set, (splits["train"], splits["val"], splits["test"]))
    if train & val or (train | val) & test:
        raise ValueError("A filename occurs in more than one split")
    if train | val != official("train") or test != official("test"):
        raise ValueError("Saved splits disagree with the official EMPS manifests")
    return splits


def read_mask(raw, name):
    with Image.open(raw / "segmaps" / name) as mask:
        labels = np.array(mask)  # Preserve 16-bit IDs, including values above 255.
    with Image.open(raw / "images" / name) as image:
        if labels.shape != (image.height, image.width) or labels.dtype.kind not in "ui":
            raise ValueError(f"Invalid instance map or shape mismatch in {name}")
    return labels


def decode_polygon(line, shape):
    """Validate a serialized YOLO row and restore its pixel coordinates."""
    fields = line.split()
    if len(fields) < 7 or len(fields) % 2 == 0 or fields[0] != "0":
        raise ValueError("Expected class 0 followed by at least three coordinate pairs")
    xy = np.asarray(fields[1:], dtype=np.float64).reshape(-1, 2)
    if not np.isfinite(xy).all() or (xy < 0).any() or (xy > 1).any():
        raise ValueError("Invalid normalized polygon coordinates")
    points = np.rint(xy * shape[::-1]).astype(np.int32)
    if (points >= shape[::-1]).any() or cv2.contourArea(points) <= 0:
        raise ValueError("Out-of-image or degenerate polygon")
    return points


def convert_mask(labels):
    """Keep each ID separate, even when neighboring particles share an edge."""
    lines, records = [], []
    for obj_id in np.unique(labels):
        if obj_id == 0:
            continue
        binary = (labels == obj_id).astype(np.uint8)
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        # One polygon per ID. Measure any loss from holes or detached fragments.
        contour = max(contours, key=cv2.contourArea).reshape(-1, 2)
        record = dict(instance_id=int(obj_id), area_px=int(binary.sum()),
                      components=len(contours), vertices=len(contour),
                      written=False, polygon_iou=0.0)
        if cv2.contourArea(contour) > 0:
            xy = contour / labels.shape[::-1]  # x / width, y / height
            line = "0 " + " ".join(f"{v:.8f}" for v in xy.ravel())
            restored = np.zeros_like(binary)
            cv2.fillPoly(restored, [decode_polygon(line, labels.shape)], 1)
            iou = np.count_nonzero(binary & restored) / np.count_nonzero(binary | restored)
            record.update(written=True, polygon_iou=iou)
            lines.append(line)
        records.append(record)
    return lines, records


def export_dataset(raw, splits, out):
    """Write into a new directory. Leave original images and test data alone."""
    out.mkdir(parents=True, exist_ok=False)
    audit = []
    for split in ("train", "val"):
        images, labels = out / "images" / split, out / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        for name in splits[split]:
            lines, rows = convert_mask(read_mask(raw, name))
            if not rows or len(lines) != len(set(lines)):
                raise ValueError(f"Empty mask or duplicate polygons in {name}")
            shutil.copyfile(raw / "images" / name, images / name)
            path = labels / Path(name).with_suffix(".txt")
            path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
            audit.extend(dict(split=split, filename=name, **row) for row in rows)
        print(f"{split} complete ({len(splits[split])} images)")

    with (out / "conversion.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(audit[0]))
        writer.writeheader()
        writer.writerows(audit)
    # Omitting 'path' makes an absolute data.yaml location portable to Colab.
    (out / "data.yaml").write_text(
        "train: images/train\nval: images/val\nnames:\n  0: particle\n",
        encoding="utf-8",
    )
    shutil.copyfile(raw / "LICENSE", out / "LICENSE")
    return audit


def package_dataset(out, splits, audit):
    """Check the files on disk, then zip only the training and validation data."""
    expected = {"train": 7317, "val": 1610}
    files = [out / "data.yaml", out / "LICENSE"]
    for split, total in expected.items():
        rows = [r for r in audit if r["split"] == split]
        if len(rows) != total or not all(r["written"] for r in rows):
            raise ValueError(f"Missing particles in {split}. Inspect conversion.csv")
        counts = {}
        for row in rows:
            key = row["filename"]
            counts[key] = counts.get(key, 0) + 1
        for name in splits[split]:
            image = out / "images" / split / name
            label = out / "labels" / split / Path(name).with_suffix(".txt")
            lines = label.read_text(encoding="utf-8").splitlines()
            if len(lines) != counts[name] or len(set(lines)) != len(lines):
                raise ValueError(f"Missing or duplicate annotations for {name}")
            with Image.open(image) as im:
                for line in lines:
                    decode_polygon(line, (im.height, im.width))
            files.extend([image, label])
    archive = out.parent / "emps_yolo.zip"
    with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=1) as z:
        for path in files:
            z.write(path, path.relative_to(out.parent).as_posix())
    with ZipFile(archive) as z:
        if len(z.namelist()) != len(files) or z.testzip() is not None:
            raise ValueError("Archive verification failed")
    return archive
