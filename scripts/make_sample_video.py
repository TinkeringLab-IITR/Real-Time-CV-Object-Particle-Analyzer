"""Makes samples/moving-sample.mp4: a drawn sample moving under a microscope, with a pause.

    python -m scripts.make_sample_video

The true sizes are known, so the script also measures the video and compares.
"""

from pathlib import Path

import cv2
import numpy as np

from particle_analyzer.analysis import analyze
from particle_analyzer.backends import ClassicalBackend
from particle_analyzer.distribution import summarize
from particle_analyzer.synthetic import SyntheticSettings, make_image
from particle_analyzer.video import RunningDistribution, video_frames

OUT = Path(__file__).parent.parent / "samples" / "moving-sample.mp4"
VIEW_WIDTH, FPS = 640, 10
VIEWS = 6
# A strip as wide as six views. The camera sees one of them at a time.
STRIP = SyntheticSettings(
    image_width=VIEWS * VIEW_WIDTH,
    particle_count=260,
    size_spread=0.35,
    median_diameter=28,
    noise=0,
)


def camera_positions() -> list[int]:
    """Left edge of the view in each frame: 3 s moving, 3 s standing still, 7 s moving."""
    end = (VIEWS - 1) * VIEW_WIDTH
    stop = round(0.3 * end)
    moving, still, again = 3 * FPS, 3 * FPS, 7 * FPS
    return [
        *np.linspace(0, stop, moving).astype(int),
        *[stop] * still,
        *np.linspace(stop, end, again).astype(int),
    ]


def main() -> None:
    strip = make_image(STRIP, seed=4)
    rng = np.random.default_rng(0)
    height = STRIP.image_height
    writer = cv2.VideoWriter(str(OUT), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (VIEW_WIDTH, height))
    for left in camera_positions():
        view = strip.image[:, left : left + VIEW_WIDTH]
        noisy = np.clip(view + rng.normal(0, 3, view.shape), 0, 255).astype(np.uint8)
        writer.write(cv2.cvtColor(noisy, cv2.COLOR_GRAY2BGR))
    writer.release()
    print(f"{OUT.name}: {OUT.stat().st_size / 1e6:.1f} MB")

    truth = summarize([particle.diameter for particle in strip.particles])
    print(f"\n{'':24}frames  particles   D10   D50   D90")
    print(
        f"{'truth':24}{'':>6}{truth.count:>11}{truth.d10:>6.1f}{truth.d50:>6.1f}{truth.d90:>6.1f}"
    )
    for skip in (True, False):
        run = RunningDistribution(skip_same_view=skip)
        for frame in video_frames(str(OUT), every_seconds=0.5):
            run.add(frame.seconds, analyze(ClassicalBackend().segment(frame.image), 5))
        found = summarize(run.diameters)
        name = "repeated views skipped" if skip else "every frame counted"
        print(
            f"{name:24}{len(run.counted):>6}{found.count:>11}"
            f"{found.d10:>6.1f}{found.d50:>6.1f}{found.d90:>6.1f}"
        )


if __name__ == "__main__":
    main()
