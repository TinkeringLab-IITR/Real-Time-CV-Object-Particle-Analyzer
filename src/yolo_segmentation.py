import numpy as np


def load_model(weights_path):
    from ultralytics import YOLO
    return YOLO(weights_path)


def segment_yolo(img_bgr, model, conf=0.25, max_det=1000):
    """Returns a label image: 1 = background, 2.. = particles. Overlaps: most confident mask wins."""
    r = model.predict(img_bgr, conf=conf, max_det=max_det, retina_masks=True, verbose=False)[0]
    h, w = img_bgr.shape[:2]
    result = np.ones((h, w), dtype=np.int32)
    if r.masks is not None:
        masks = r.masks.data.cpu().numpy()
        scores = r.boxes.conf.cpu().numpy()
        for rank, i in enumerate(np.argsort(scores)):      # low confidence first, high last
            result[masks[i] > 0.5] = rank + 2
    return result