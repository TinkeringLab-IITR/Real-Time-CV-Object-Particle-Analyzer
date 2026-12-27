"""Drawing the coloured result picture."""
import cv2
import numpy as np


def _colour(i: int):
    # golden-ratio steps through the hue wheel give neighbouring ids clearly different colours
    hue = int((i * 0.61803398875 % 1.0) * 179)
    bgr = cv2.cvtColor(np.uint8([[[hue, 200, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return tuple(int(v) for v in bgr)


def draw_overlay(img_bgr, table, contours, show_ids=True, alpha=0.35):
    if img_bgr.ndim == 2:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    base = img_bgr[:, :, :3].copy()
    fill = base.copy()
    for i, c in enumerate(contours, start=1):
        cv2.drawContours(fill, [c], -1, _colour(i), cv2.FILLED)
    out = cv2.addWeighted(fill, alpha, base, 1 - alpha, 0)
    for i, c in enumerate(contours, start=1):
        cv2.drawContours(out, [c], -1, _colour(i), 1, cv2.LINE_AA)
    if show_ids and len(table):
        scale = max(0.3, min(out.shape[:2]) / 1400)
        for _, r in table.iterrows():
            cv2.putText(out, str(int(r.particle_id)),
                        (int(r.centroid_x_px) - 6, int(r.centroid_y_px) + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)
    return out