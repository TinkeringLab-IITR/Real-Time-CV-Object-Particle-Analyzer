from dataclasses import dataclass

import numpy as np

from src.instance_masks import InstanceMask


@dataclass
class ParticlePredictions:
    instances: list
    scores: list
    empty_scores: list


def as_numpy(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def extract_instances(result, expected_shape):
    shape = tuple(expected_shape[:2])
    if tuple(result.orig_shape) != shape:
        raise ValueError("Prediction original shape differs from input image")
    scores = as_numpy(result.boxes.conf).reshape(-1) if result.boxes is not None else np.empty(0)
    if result.masks is None:
        if len(scores):
            raise ValueError("Model returned detections without instance masks")
        return ParticlePredictions([], [], [])
    data = result.masks.data
    if len(data) != len(scores):
        raise ValueError("Mask and confidence counts differ")
    if tuple(data.shape[1:]) != shape:
        raise ValueError("Expected original-size masks; check retina_masks=True")
    instances, kept, empty = [], [], []
    for i, score in enumerate(scores):
        score = float(score)
        if not np.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError("Invalid prediction confidence")
        mask = as_numpy(data[i]) > 0.5
        if not mask.any():
            empty.append(score)
            continue
        instances.append(InstanceMask.from_mask(mask))
        kept.append(score)
    return ParticlePredictions(instances, kept, empty)


def predict_instances(model, image, imgsz=640, conf=0.05, iou=0.7,
                      max_det=600, device="0"):
    result = model.predict(
        source=image, imgsz=imgsz, conf=conf, iou=iou, max_det=max_det,
        device=device, retina_masks=True, verbose=False, save=False
    )[0]
    return extract_instances(result, image.shape)
