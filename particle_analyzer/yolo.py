"""Find particles with a neural network: YOLOv8-seg, trained on hand-outlined powder photos.

It gives the same kind of label image as the classical way, so measuring, calibration and
statistics don't need to know which of the two found the particles (see backends.py).

Ultralytics and PyTorch are large (over 1 GB) and only needed here. So they are not in
requirements.txt, and they are imported when a model is loaded, not at the top of this file:

    pip install -r requirements-yolo.txt
"""

from pathlib import Path

import cv2
import numpy as np

from particle_analyzer.preprocessing import to_grayscale

# Trained by scripts/train_yolo.py on the SEM powder photos (docs/DATASET.md).
DEFAULT_WEIGHTS = Path(__file__).parent.parent / "models" / "powder-yolov8n-seg.pt"

# Photos are scaled so that the longer side has this many pixels, in training and in use.
IMAGE_SIZE = 640
MAX_PARTICLES = 1000  # Ultralytics stops at 300 by default, and crowded photos have more


# The network's masks often stop this close to the edge of the photo, although the particle goes on.
# Found by looking at the training photos (docs/WALKTHROUGH.md, Day 10).
EDGE_GAP = 2


class YoloUnavailable(RuntimeError):
    """Ultralytics isn't installed or the weights are missing. The message says what to do."""


class YoloBackend:
    name = "YOLOv8-seg"

    def __init__(self, model, confidence: float = 0.25):
        """`model` is a loaded Ultralytics model. Use `YoloBackend.load()` to get one from a file.

        `confidence` is how sure the network must be, from 0 to 1. Lower finds more particles, and
        more things that aren't particles.
        """
        if not 0 < confidence < 1:
            raise ValueError("confidence must be between 0 and 1")
        self.model = model
        self.confidence = confidence

    @classmethod
    def load(cls, weights: Path | str = DEFAULT_WEIGHTS, confidence: float = 0.25) -> "YoloBackend":
        try:
            from ultralytics import YOLO
        except ImportError:
            raise YoloUnavailable(
                "YOLO needs extra packages: pip install -r requirements-yolo.txt"
            ) from None
        if not Path(weights).is_file():
            # Checked here because Ultralytics would try to download a file with this name.
            raise YoloUnavailable(f"No weights at {weights}. Make them with scripts.train_yolo")
        return cls(YOLO(str(weights)), confidence)

    def segment(self, image: np.ndarray) -> np.ndarray:
        """Label image: 0 is background, 1 is the first particle, and so on."""
        # The same conversion as in the classical way, so 16-bit and colour photos work here too.
        # The network expects three colour channels, so the grey one is repeated.
        photo = cv2.cvtColor(to_grayscale(image), cv2.COLOR_GRAY2BGR)
        result = self.model.predict(
            photo,
            imgsz=IMAGE_SIZE,
            conf=self.confidence,
            max_det=MAX_PARTICLES,
            retina_masks=True,  # masks in the size of the photo, not of the shrunken copy
            verbose=False,
        )[0]
        if result.masks is None:  # nothing found
            return np.zeros(photo.shape[:2], dtype=np.int32)
        masks = result.masks.data.cpu().numpy() > 0.5
        return close_edge_gap(paint_masks(masks, result.boxes.conf.cpu().numpy()))


def paint_masks(masks: np.ndarray, confidences: np.ndarray) -> np.ndarray:
    """Combine one mask per particle (count x height x width) into one label image.

    Masks may overlap, but in a label image a pixel belongs to one particle. The more confident one
    gets it: paint from the least to the most confident, so that later ones cover earlier ones.
    """
    labels = np.zeros(masks.shape[1:], dtype=np.int32)
    for number, index in enumerate(np.argsort(confidences), start=1):
        labels[masks[index]] = number
    return labels


def close_edge_gap(labels: np.ndarray, gap: int = EDGE_GAP) -> np.ndarray:
    """Extend particles that stop within `gap` pixels of the photo's edge up to the edge itself.

    Without this, a particle that is cut off by the edge looks whole, and is measured too small.
    """
    labels = labels.copy()
    # Each view shows the same array with another side on top, so one rule does all four sides.
    for side in (labels, labels[::-1], labels.T, labels.T[::-1]):
        border = side[:gap]
        border[:] = np.where(border == 0, side[gap], border)  # the first row inside, repeated
    return labels
