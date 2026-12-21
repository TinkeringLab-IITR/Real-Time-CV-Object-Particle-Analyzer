"""Video, webcam, and image input helpers for Week 1."""

from pathlib import Path
from typing import Optional, Tuple
import cv2
import numpy as np

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


class FrameSource:
    """Unified reader for a live webcam, a video file, or a single image."""

    def __init__(
        self,
        source: Optional[str] = None,
        camera_index: int = 0,
        width: int = 1280,
        height: int = 720,
        loop_video: bool = True,
    ) -> None:
        self.loop_video = loop_video
        self.is_image = False
        self._image: Optional[np.ndarray] = None
        self._cap: Optional[cv2.VideoCapture] = None

        if source is not None:
            path = Path(source)
            if not path.exists():
                raise FileNotFoundError(f"Input file not found: {source}")

            if path.suffix.lower() in IMAGE_EXTENSIONS:
                img = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if img is None:
                    raise ValueError(f"Could not decode image: {source}")
                self._image = img
                self.is_image = True
                return

            cap = cv2.VideoCapture(str(path))
            if not cap.isOpened():
                raise RuntimeError(f"Could not open video file: {source}")
            self._cap = cap
            return

        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open webcam index {camera_index}")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap = cap

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Return (ok, BGR frame)."""
        if self.is_image:
            return (True, self._image.copy()) if self._image is not None else (False, None)

        if self._cap is None:
            return False, None

        ok, frame = self._cap.read()
        if ok and frame is not None:
            return True, frame

        if self.loop_video:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._cap.read()
            if ok and frame is not None:
                return True, frame

        return False, None

    def release(self) -> None:
        """Close the underlying video capture handle."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
