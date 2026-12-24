"""Week 2: Real-time multi-object centroid tracker and live HUD renderer."""

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Tuple
import cv2
import numpy as np

from contours import ParticleMetrics

# Distinct, high-contrast BGR palette for tracked IDs
TRACK_PALETTE: List[Tuple[int, int, int]] = [
    (60, 190, 75),
    (230, 145, 35),
    (70, 95, 235),
    (195, 75, 195),
    (40, 185, 215),
    (155, 130, 45),
    (80, 135, 245),
    (130, 75, 210),
]


@dataclass
class TrackedObject:
    """State of a tracked particle across consecutive video frames."""

    track_id: int
    centroid: Tuple[int, int]
    bbox: Tuple[int, int, int, int]
    area_px: float
    equiv_diameter_px: float
    trail: Deque[Tuple[int, int]] = field(default_factory=lambda: deque(maxlen=25))
    disappeared: int = 0


class CentroidTracker:
    """
    Lightweight nearest-neighbor centroid tracker with persistent IDs and motion trails.
    Requires only NumPy (no SciPy dependency).
    """

    def __init__(
        self,
        max_disappeared: int = 12,
        max_distance: float = 80.0,
        trail_length: int = 25,
    ) -> None:
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.trail_length = trail_length
        self.next_track_id = 1
        self.objects: Dict[int, TrackedObject] = {}
        self.total_unique_seen = 0

    def _register(self, m: ParticleMetrics) -> None:
        trail: Deque[Tuple[int, int]] = deque(maxlen=self.trail_length)
        trail.append(m.centroid)
        self.objects[self.next_track_id] = TrackedObject(
            track_id=self.next_track_id,
            centroid=m.centroid,
            bbox=m.bbox,
            area_px=m.area_px,
            equiv_diameter_px=m.equiv_diameter_px,
            trail=trail,
            disappeared=0,
        )
        self.next_track_id += 1
        self.total_unique_seen += 1

    def _deregister(self, track_id: int) -> None:
        self.objects.pop(track_id, None)

    def update(self, detections: List[ParticleMetrics]) -> List[TrackedObject]:
        """Match current frame detections to existing tracks and return active tracked objects."""
        if not detections:
            for tid in list(self.objects.keys()):
                self.objects[tid].disappeared += 1
                if self.objects[tid].disappeared > self.max_disappeared:
                    self._deregister(tid)
            return list(self.objects.values())

        if not self.objects:
            for det in detections:
                self._register(det)
            return list(self.objects.values())

        track_ids = list(self.objects.keys())
        existing_pts = np.array([self.objects[tid].centroid for tid in track_ids], dtype=np.float32)
        input_pts = np.array([det.centroid for det in detections], dtype=np.float32)

        # Pairwise Euclidean distance matrix (num_tracks x num_detections)
        diff = existing_pts[:, None, :] - input_pts[None, :, :]
        dist_matrix = np.hypot(diff[:, :, 0], diff[:, :, 1])

        # Greedy assignment in ascending order of pairwise distance
        flat_order = np.argsort(dist_matrix, axis=None)
        used_rows = set()
        used_cols = set()

        for flat_idx in flat_order:
            row = int(flat_idx // dist_matrix.shape[1])
            col = int(flat_idx % dist_matrix.shape[1])
            if row in used_rows or col in used_cols:
                continue
            if float(dist_matrix[row, col]) > self.max_distance:
                break

            tid = track_ids[row]
            det = detections[col]
            obj = self.objects[tid]
            obj.centroid = det.centroid
            obj.bbox = det.bbox
            obj.area_px = det.area_px
            obj.equiv_diameter_px = det.equiv_diameter_px
            obj.trail.append(det.centroid)
            obj.disappeared = 0

            used_rows.add(row)
            used_cols.add(col)

        # Handle unmatched existing tracks
        for row, tid in enumerate(track_ids):
            if row not in used_rows:
                self.objects[tid].disappeared += 1
                if self.objects[tid].disappeared > self.max_disappeared:
                    self._deregister(tid)

        # Register unmatched new detections
        for col, det in enumerate(detections):
            if col not in used_cols:
                self._register(det)

        return sorted(self.objects.values(), key=lambda o: o.track_id)


def annotate_tracked_frame(
    bgr_frame: np.ndarray,
    tracked_objects: List[TrackedObject],
    contours: List[np.ndarray],
    fps: float = 0.0,
    total_seen: int = 0,
    mode_label: str = "Watershed",
    show_trails: bool = True,
) -> np.ndarray:
    """Render live bounding boxes, contour outlines, persistent Track IDs, trails, and FPS HUD."""
    annotated = bgr_frame.copy()

    if contours:
        cv2.drawContours(annotated, contours, -1, (0, 200, 80), 2, cv2.LINE_AA)

    for obj in tracked_objects:
        color = TRACK_PALETTE[(obj.track_id - 1) % len(TRACK_PALETTE)]
        x, y, w, h = obj.bbox
        cx, cy = obj.centroid

        if show_trails and len(obj.trail) >= 2:
            pts = list(obj.trail)
            for i in range(1, len(pts)):
                thickness = max(1, int(round(1.0 + 2.0 * (i / len(pts)))))
                cv2.line(annotated, pts[i - 1], pts[i], color, thickness, cv2.LINE_AA)

        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
        cv2.circle(annotated, (cx, cy), 4, color, -1, cv2.LINE_AA)

        label = f"ID #{obj.track_id} ({obj.equiv_diameter_px:.0f}px)"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        lx = min(max(4, x), max(4, annotated.shape[1] - tw - 10))
        ly = max(th + 46, y - 5)
        cv2.rectangle(
            annotated,
            (lx - 2, ly - th - 4),
            (lx + tw + 4, ly + baseline),
            (22, 24, 28),
            cv2.FILLED,
        )
        cv2.putText(
            annotated,
            label,
            (lx + 1, ly - 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # Top real-time HUD bar
    fps_str = f"{fps:.1f} FPS" if fps > 0 else "Static"
    seen_count = max(total_seen, len(tracked_objects))
    hud = (
        f"Live Count: {len(tracked_objects)}  |  "
        f"Unique Seen: {seen_count}  |  "
        f"{mode_label}  |  {fps_str}"
    )
    (hw, hh), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
    cv2.rectangle(annotated, (8, 8), (24 + hw, 24 + hh), (20, 24, 30), cv2.FILLED)
    cv2.putText(
        annotated,
        hud,
        (16, 17 + hh),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return annotated
