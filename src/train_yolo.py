import argparse
from pathlib import Path
from ultralytics import YOLO

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--name", default="emps_yolov8n")
    args = parser.parse_args()

    for path in (args.data, args.weights):
        if not path.is_file():
            raise FileNotFoundError(path)

    model = YOLO(str(args.weights.resolve()))

    model.train(
        data=str(args.data.resolve()),
        epochs=args.epochs,
        imgsz=640,
        batch=args.batch,
        device=args.device,
        workers=0,
        max_det=600,
        patience=15,
        seed=42,
        project=str(args.runs.resolve()),
        name=args.name
    )

if __name__ == "__main__":
    main()
