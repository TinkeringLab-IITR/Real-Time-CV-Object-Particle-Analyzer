"""Find particles with a neural network: YOLOv8-seg, trained on hand-outlined powder photos.

It gives the same kind of label image as the classical way, so measuring, calibration and
statistics don't need to know which of the two found the particles (see backends.py).

The network was trained with Ultralytics and PyTorch, which are over 1 GB together. Using it needs
neither: scripts/train_yolo.py saves it as an ONNX file, a common format for finished networks, and
the small package ONNX Runtime does the arithmetic. What Ultralytics does before and after the
network is done here instead: `fit_photo`, `drop_duplicates` and `draw_mask`.
"""

from pathlib import Path

import cv2
import numpy as np

from particle_analyzer.preprocessing import to_grayscale

# Trained by scripts/train_yolo.py on the SEM powder photos (docs/DATASET.md).
DEFAULT_WEIGHTS = Path(__file__).parent.parent / "models" / "powder-yolov8n-seg.onnx"

# Photos are scaled so that the longer side has this many pixels, in training and in use.
IMAGE_SIZE = 640
STRIDE = 32  # the network halves the photo five times, so both sides must be multiples of 32
PADDING_GREY = 114  # the grey that Ultralytics fills up with in training

MAX_PARTICLES = 1000  # Ultralytics stops at 300 by default, and crowded photos have more
MAX_OVERLAP = 0.5  # two boxes that share more than this are the same particle found twice

# The network's masks often stop this close to the edge of the photo, although the particle goes on.
# Found by looking at the training photos (docs/WALKTHROUGH.md, Day 10).
EDGE_GAP = 2


class YoloUnavailable(RuntimeError):
    """ONNX Runtime isn't installed or the weights are missing. The message says what to do."""


class YoloBackend:
    name = "YOLOv8-seg"

    def __init__(self, network, confidence: float = 0.25, dark_particles: bool = False):
        """`network` turns a prepared photo into the two raw outputs that `segment` describes.
        Use `YoloBackend.load()` to get one from a file.

        `confidence` is how sure the network must be, from 0 to 1. Lower finds more particles, and
        more things that aren't particles.

        `dark_particles`: the network learned from bright particles on a dark background. With True
        it gets the negative of the photo, in which dark particles are bright.
        """
        if not 0 < confidence < 1:
            raise ValueError("confidence must be between 0 and 1")
        self.network = network
        self.confidence = confidence
        self.dark_particles = dark_particles

    @classmethod
    def load(cls, weights: Path | str = DEFAULT_WEIGHTS, confidence: float = 0.25) -> "YoloBackend":
        try:
            import onnxruntime
        except ImportError:
            raise YoloUnavailable(
                "YOLO needs ONNX Runtime: pip install -r requirements.txt"
            ) from None
        if not Path(weights).is_file():
            raise YoloUnavailable(f"No weights at {weights}. Make them with scripts.train_yolo")
        session = onnxruntime.InferenceSession(str(weights), providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name
        return cls(lambda pixels: session.run(None, {input_name: pixels}), confidence)

    def segment(self, image: np.ndarray) -> np.ndarray:
        """Label image: 0 is background, 1 is the first particle, and so on."""
        # The same conversion as in the classical way, so 16-bit and colour photos work here too.
        photo = to_grayscale(image)
        if self.dark_particles:
            photo = 255 - photo
        prepared, inside = fit_photo(photo)
        # The network expects a batch of photos with three colour channels and values from 0 to 1.
        pixels = np.repeat(prepared[None, None], 3, axis=1).astype(np.float32) / 255

        # `candidates` has one column per possible particle: the centre, width and height of its
        # box, the confidence, and 32 weights. `shapes` are 32 basic shapes found in this photo.
        candidates, shapes = (output[0] for output in self.network(pixels))
        candidates = candidates.T[candidates[4] > self.confidence]
        candidates = candidates[np.argsort(-candidates[:, 4], kind="stable")]  # surest first

        centres, sizes = candidates[:, 0:2], candidates[:, 2:4]
        boxes = np.hstack([centres - sizes / 2, centres + sizes / 2])  # left, top, right, bottom
        keep = drop_duplicates(boxes)[:MAX_PARTICLES]

        labels = np.zeros(photo.shape, dtype=np.int32)
        # Masks may overlap, but in a label image a pixel belongs to one particle. The more
        # confident one gets it: paint it later, so that it covers the others.
        for number, index in enumerate(reversed(keep), start=1):
            mask = draw_mask(candidates[index, 5:], shapes, boxes[index], prepared.shape, inside)
            mask = cv2.resize(mask, photo.shape[::-1], interpolation=cv2.INTER_LINEAR)
            labels[mask > 0] = number
        return close_edge_gap(labels)


def fit_photo(photo: np.ndarray) -> tuple[np.ndarray, tuple[slice, slice]]:
    """Scale a photo so that its longer side is IMAGE_SIZE, and add grey on both sides of the
    shorter one until it is a multiple of STRIDE. Also returns where the photo is in the result.
    """
    scale = IMAGE_SIZE / max(photo.shape)
    height, width = (max(round(side * scale), 1) for side in photo.shape)
    small = cv2.resize(photo, (width, height), interpolation=cv2.INTER_LINEAR)
    # -height % STRIDE is what is missing to the next multiple. Half of it goes on top.
    top, left = (-height % STRIDE) // 2, (-width % STRIDE) // 2
    full_height, full_width = height + -height % STRIDE, width + -width % STRIDE
    prepared = np.full((full_height, full_width), PADDING_GREY, dtype=np.uint8)
    inside = (slice(top, top + height), slice(left, left + width))
    prepared[inside] = small
    return prepared, inside


def drop_duplicates(boxes: np.ndarray) -> list[int]:
    """The network often finds a particle several times. Keep only the most confident one.

    `boxes` are sorted, most confident first. Take the first, drop all that overlap it by more than
    MAX_OVERLAP, and repeat with the rest. Returns the numbers of the boxes to keep. This is called
    non-maximum suppression.
    """
    areas = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    waiting = np.arange(len(boxes))
    keep = []
    while len(waiting):
        best, waiting = waiting[0], waiting[1:]
        keep.append(int(best))
        top_left = np.maximum(boxes[best, :2], boxes[waiting, :2])
        bottom_right = np.minimum(boxes[best, 2:], boxes[waiting, 2:])
        shared = np.prod(np.clip(bottom_right - top_left, 0, None), axis=1)
        overlap = shared / (areas[best] + areas[waiting] - shared)  # shared area / total area
        waiting = waiting[overlap <= MAX_OVERLAP]
    return keep


def draw_mask(weights, shapes, box, size, inside) -> np.ndarray:
    """One particle in the prepared photo, without the grey: above 0 is particle, below is not.

    The network doesn't draw every particle by itself. It finds 32 basic shapes, at a quarter of the
    size, and mixes them: the mask is the sum of the shapes, each times the weight for it.
    """
    mixed = np.tensordot(weights, shapes, axes=1).astype(np.float32)
    mask = cv2.resize(mixed, size[::-1], interpolation=cv2.INTER_LINEAR)
    # The mix also lights up in other particles, so only the inside of the box counts.
    left, top, right, bottom = np.ceil(box).astype(int)
    outside = np.ones(size, dtype=bool)
    outside[max(top, 0) : max(bottom, 0), max(left, 0) : max(right, 0)] = False
    mask[outside] = np.minimum(mask[outside], -1)
    return mask[inside]


def close_edge_gap(labels: np.ndarray, gap: int = EDGE_GAP) -> np.ndarray:
    """Extend particles that stop within `gap` pixels of the photo's edge up to the edge itself.

    Without this, a particle that is cut off by the edge looks whole, and is measured too small.
    """
    labels = labels.copy()
    if min(labels.shape) <= gap:  # a strip so thin that it is nothing but edge
        return labels
    # Each view shows the same array with another side on top, so one rule does all four sides.
    for side in (labels, labels[::-1], labels.T, labels.T[::-1]):
        border = side[:gap]
        border[:] = np.where(border == 0, side[gap], border)  # the first row inside, repeated
    return labels
