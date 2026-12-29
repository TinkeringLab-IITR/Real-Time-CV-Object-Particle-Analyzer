"""
segment.py
----------
Finds particles in an image using two methods:
1. Your trained YOLOv8n-seg model (best.pt)
2. A simple OpenCV watershed baseline (for comparison)

Both functions return:
- masks: a list of 2D True/False arrays (one mask per particle)
- confidences: a list of confidence scores (None for watershed)
- classes: a list of class names ("sharp")
"""

import cv2
import numpy as np
from ultralytics import YOLO


def load_model(model_path="best.pt"):
    """Load the trained YOLO segmentation model."""
    return YOLO(model_path)


def _map_class_name(cls_id, model_names):
    """Map detections to "sharp" (one-class models like best.pt)."""
    return "sharp"


def segment_yolo(image_rgb, model, conf=0.25, imgsz=1024):
    """Run YOLOv8n-seg on an RGB image and return masks, scores, and classes."""
    height, width = image_rgb.shape[:2]

    # OpenCV/Ultralytics expect BGR color order.
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    # retina_masks=True gives cleaner masks at the original image size.
    results = model.predict(
        source=image_bgr,
        conf=conf,
        imgsz=imgsz,
        retina_masks=True,
        verbose=False,
    )

    result = results[0]
    masks = []
    confidences = []
    classes = []

    if result.masks is None or len(result.masks.data) == 0:
        return masks, confidences, classes

    raw_masks = result.masks.data.cpu().numpy()
    raw_confs = result.boxes.conf.cpu().numpy() if result.boxes is not None else [None] * len(raw_masks)
    raw_clss = result.boxes.cls.cpu().numpy() if result.boxes is not None else [0] * len(raw_masks)
    model_names = model.names if hasattr(model, "names") and model.names else {}

    for raw_mask, score, cls_id in zip(raw_masks, raw_confs, raw_clss):
        # Resize only if the mask shape does not match the original image.
        if raw_mask.shape != (height, width):
            raw_mask = cv2.resize(raw_mask, (width, height), interpolation=cv2.INTER_NEAREST)
        mask = raw_mask > 0.5
        if np.any(mask):
            # Keep only the largest connected component to drop stray specks.
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
            if num_labels > 2:
                largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                mask = labels == largest_label
            masks.append(mask)
            confidences.append(float(score) if score is not None else None)
            classes.append(_map_class_name(cls_id, model_names))

    return masks, confidences, classes


def segment_watershed(image_rgb, min_area=30):
    """
    Simple OpenCV watershed baseline to separate touching particles.
    This does NOT use AI — it uses brightness threshold + distance transform.
    """
    height, width = image_rgb.shape[:2]
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    # 1. Convert to grayscale and smooth small noise.
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # 2. Automatic black/white threshold (Otsu).
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Flip the mask if the background ended up white (particles should be white).
    if np.mean(binary == 255) > 0.6:
        binary = cv2.bitwise_not(binary)

    # 3. Clean tiny specks with morphological opening.
    kernel = np.ones((3, 3), np.uint8)
    clean = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)

    # 4. Sure background is everything far outside the white shapes.
    sure_bg = cv2.dilate(clean, kernel, iterations=3)

    # 5. Sure foreground is the center of each particle (far from edges).
    dist = cv2.distanceTransform(clean, cv2.DIST_L2, 5)
    if dist.max() == 0:
        return [], [], []
    _, sure_fg = cv2.threshold(dist, 0.4 * dist.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)

    # 6. Unknown region is the border zone between sure_fg and sure_bg.
    unknown = cv2.subtract(sure_bg, sure_fg)

    # 7. Label each center region and run watershed.
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(image_bgr, markers)

    # 8. Turn each marker label into its own True/False mask.
    # Labels: -1 = boundary, 1 = background, 2+ = particles.
    masks = []
    for label in np.unique(markers):
        if label <= 1:
            continue
        mask = markers == label
        if np.count_nonzero(mask) >= min_area and mask.shape == (height, width):
            masks.append(mask)

    confidences = [None] * len(masks)
    classes = ["sharp"] * len(masks)
    return masks, confidences, classes


def draw_overlay(image_rgb, masks, touches_edge=None, overlapping=None, classes=None, show_labels=True):
    """
    Draw particle outlines on a copy of the image.
    Outline color priority:
    - Orange:  touches the image edge (left out of statistics)
    - Magenta: overlaps or is within 3 px of another mask (left out of statistics)
    - Green:   valid sharp bead (counted in statistics)
    """
    overlay = image_rgb.copy()

    if touches_edge is None:
        touches_edge = [False] * len(masks)
    if overlapping is None:
        overlapping = [False] * len(masks)
    if classes is None:
        classes = ["sharp"] * len(masks)

    for idx, (mask, is_edge, is_overlap, cls_name) in enumerate(
        zip(masks, touches_edge, overlapping, classes), start=1
    ):
        mask_u8 = mask.astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # RGB colors following the documented priority order.
        if is_edge:
            color = (255, 140, 0)     # orange
        elif is_overlap:
            color = (255, 0, 255)     # magenta
        else:
            color = (0, 220, 90)      # green
        cv2.drawContours(overlay, contours, -1, color, 2)

        if show_labels and contours:
            largest = max(contours, key=cv2.contourArea)
            moments = cv2.moments(largest)
            if moments["m00"] > 0:
                cx = int(moments["m10"] / moments["m00"])
                cy = int(moments["m01"] / moments["m00"])
                cv2.putText(
                    overlay,
                    str(idx),
                    (cx - 6, cy + 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1,
                    cv2.LINE_AA,
                )

    return overlay
