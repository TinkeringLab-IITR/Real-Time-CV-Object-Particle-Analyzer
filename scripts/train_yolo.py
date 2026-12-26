"""Teach YOLOv8-seg what a powder particle looks like, starting from the published weights.

Needs the converted dataset (scripts.convert_coco) and `pip install -r requirements-yolo.txt`. Run
from the project folder. It takes about an hour on a laptop without a graphics card:

    python -m scripts.train_yolo data/raw/powder-sem

Only the photos in train/ are learned from. The photos in valid/ are never used to make a choice
here, not even when to stop, so that scripts.compare_backends can score the result on them fairly.
"""

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

from particle_analyzer.yolo import DEFAULT_WEIGHTS, IMAGE_SIZE

RUN_FOLDER = Path("runs/train")  # not in git


def train(data_yaml: Path, start_weights: str, epochs: int) -> Path:
    """Train, and return where the finished weights are."""
    model = YOLO(start_weights)  # "yolov8n-seg.pt" is downloaded if it isn't here yet
    model.train(
        data=str(data_yaml.resolve()),
        epochs=epochs,
        imgsz=IMAGE_SIZE,
        batch=8,
        device="cpu",
        seed=0,
        # Ultralytics normally checks valid/ after every epoch and keeps the best epoch. That would
        # choose the model with the photos that must judge it later. So: no check, keep the last.
        val=False,
        # Extra variety. A powder has no "up", so mirrored photos are just as real.
        fliplr=0.5,
        flipud=0.5,
        plots=False,
        project=str(RUN_FOLDER.resolve()),
        name="powder",
        exist_ok=True,
    )
    return RUN_FOLDER / "powder/weights/last.pt"


def save_as_onnx(weights: Path) -> Path:
    """Write the network as an ONNX file next to `weights`. That is the one the app uses."""
    # dynamic: photos don't have to be square.
    return Path(YOLO(str(weights)).export(format="onnx", imgsz=IMAGE_SIZE, dynamic=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="the folder with data.yaml in it")
    parser.add_argument("--epochs", type=int, default=25, help="how often to see every photo")
    parser.add_argument("--start", default="yolov8n-seg.pt", help="weights to start from")
    parser.add_argument("--out", type=Path, default=DEFAULT_WEIGHTS.with_suffix(".pt"))
    args = parser.parse_args()

    finished = train(args.folder / "data.yaml", args.start, args.epochs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(finished, args.out)
    print(f"Saved the trained weights to {args.out} and {save_as_onnx(args.out)}")


if __name__ == "__main__":
    main()
