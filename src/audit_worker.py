import argparse
import hashlib
import os
from pathlib import Path

import numpy as np

from src.instance_masks import InstanceMask
from src.yolo_inference import ParticlePredictions, predict_instances

ROOT = Path(__file__).resolve().parents[1]
PROJECTS = ROOT.parent
CHECKPOINT = "a9c9760ade7bb4c56e2ed6928b01244b1d4b8ab8a1e97cac1a7225a7e8e9047f"


def weights_path():
    return Path(os.getenv("PARTICLELENS_WEIGHTS") or
                PROJECTS / "particle-yolo-runs/emps_yolov8s/weights/best.pt")


def write_predictions(path, predictions, shape):
    if len(predictions.instances) != len(predictions.scores):
        raise ValueError("Each mask must have a confidence score")
    packed = {}
    for i, obj in enumerate(predictions.instances):
        obj.slices(shape)
        packed[f"m{i}"] = np.packbits(obj.pixels)
    np.savez_compressed(path, shape=shape[:2], scores=predictions.scores,
                        discarded=predictions.empty_scores,
                        boxes=np.array([o.bounds for o in predictions.instances],
                                       dtype=np.int64).reshape(-1, 4), **packed)


def read_predictions(path, shape):
    with np.load(path, allow_pickle=False) as data:
        if tuple(data["shape"]) != tuple(shape[:2]):
            raise ValueError("Image and mask sizes differ")
        scores = data["scores"].tolist()
        boxes = data["boxes"]
        if len(boxes) != len(scores):
            raise ValueError("Unexpected confidence count")
        objects = []
        for i, (x, y, w, h) in enumerate(boxes.tolist()):
            raw = np.unpackbits(data[f"m{i}"], count=w*h).reshape(h, w)
            obj = InstanceMask(x, y, raw)
            obj.slices(shape)
            objects.append(obj)
        return ParticlePredictions(objects, scores, data["discarded"].tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    weights = weights_path()
    if hashlib.sha256(weights.read_bytes()).hexdigest() != CHECKPOINT:
        raise ValueError("Expected the validated YOLOv8s checkpoint. Check best.pt.")
    import torch
    from ultralytics import YOLO
    image = np.load(args.image, allow_pickle=False)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected an 8-bit BGR image")
    device = "0" if torch.cuda.is_available() else "cpu"
    model = YOLO(str(weights))
    result = predict_instances(model, image, imgsz=640, conf=0.05, iou=0.70,
                               max_det=600, device=device)
    write_predictions(args.output, result, image.shape)


if __name__ == "__main__":
    main()
