"""Real-time analysis from a webcam or a video file.

    python live.py                                   # webcam 0
    python live.py --source path/to/video.mp4
Press q to quit, s to save the current frame and its table.
"""
import argparse
import pathlib
import time

import cv2

from particle_analyzer import Config, analyze
from particle_analyzer.psd import summarize
from particle_analyzer.report import particles_csv
from particle_analyzer.video import frame_stream


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0", help="camera number or video path")
    parser.add_argument("--min-area", type=int, default=30)
    parser.add_argument("--max-side", type=int, default=640, help="shrink frames to this size for speed")
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    cfg = Config(min_area_px=args.min_area, max_side=args.max_side)
    fps = 0.0

    for frame in frame_stream(source):
        start = time.perf_counter()
        result = analyze(frame, cfg, show_ids=False)
        elapsed = time.perf_counter() - start
        fps = 0.9 * fps + 0.1 / elapsed if fps else 1 / elapsed      # smoothed, so it doesn't flicker

        sizes = result.table["equiv_diameter_px"].to_numpy() if len(result.table) else []
        stats = summarize(sizes)
        text = f"count {len(result.table)}   D50 {stats.get('D50', 0):.1f}px   {fps:.0f} analyses/s"

        view = result.overlay
        cv2.rectangle(view, (0, 0), (view.shape[1], 26), (0, 0, 0), -1)
        cv2.putText(view, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow("live particle analyzer (q = quit, s = save)", view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            out = pathlib.Path("results")
            out.mkdir(exist_ok=True)
            stamp = time.strftime("%H%M%S")
            cv2.imwrite(str(out / f"live_{stamp}.png"), view)
            (out / f"live_{stamp}.csv").write_bytes(particles_csv(result.table))
            print("saved", stamp)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()