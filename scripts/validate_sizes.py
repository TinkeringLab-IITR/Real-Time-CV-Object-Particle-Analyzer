"""Can the reported numbers be trusted? Two checks for the validation chapter of the README.

1. D10, D50 and D90 of real photos, against the same values from outlines drawn by a person. Only
   photos in valid/, which neither method has seen.
2. The ± next to a D value. Take many samples from a powder whose D values are known, and count how
   often the truth lies within the ±.

Prints both tables and saves docs/images/validation.png. Run from the project folder:

    python -m scripts.validate_sizes data/raw/powder-sem
"""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import NullFormatter, ScalarFormatter

from particle_analyzer.backends import Backend
from particle_analyzer.charts import BLUE, GRID
from particle_analyzer.dataset import load_dataset
from particle_analyzer.distribution import Weighting, percentile, percentile_uncertainty
from particle_analyzer.yolo import YoloBackend
from scripts.compare_backends import MIN_DIAMETER, TUNED, counted_diameters

PERCENTS = (10, 50, 90)
WEIGHTINGS: tuple[Weighting, ...] = ("number", "volume")
PICTURE = Path("docs/images/validation.png")
GRAY = "#5f6368"

# The powder for the second check: log-normal, like the drawn images. 15 µm and 0.35 are the same
# middle size and spread as in scripts/size_distribution.py.
MEDIAN, SPREAD = 15.0, 0.35
SAMPLE_SIZES = (30, 100, 400)
SAMPLES = 400

SizePair = tuple[np.ndarray, np.ndarray]  # one photo: sizes found, sizes drawn by hand


def d_value_errors(pairs: list[SizePair], percent: float, weighting: Weighting) -> np.ndarray:
    """One error per photo. +0.1 means that the measured D value is 10% too large.

    Photos in which nothing was found, or nothing was drawn, have no D value and are left out.
    """
    return np.array(
        [
            percentile(found, percent, weighting) / percentile(true, percent, weighting) - 1
            for found, true in pairs
            if found.size and true.size
        ]
    )


def print_photo_table(pairs: dict[str, list[SizePair]]) -> None:
    print("| Method | Weighting | Value | Typical error | Middle | Worst photo | Within 10% |")
    print("|---|---|---|---|---|---|---|")
    for name, photos in pairs.items():
        for weighting in WEIGHTINGS:
            for percent in PERCENTS:
                errors = d_value_errors(photos, percent, weighting)
                worst = errors[np.argmax(np.abs(errors))]
                print(
                    f"| {name} | {weighting} | D{percent} | {np.median(np.abs(errors)):.1%} "
                    f"| {np.median(errors):+.1%} | {worst:+.1%} "
                    f"| {np.count_nonzero(np.abs(errors) <= 0.1)} of {errors.size} |"
                )


def true_d_value(percent: float, weighting: Weighting) -> float:
    """The D value of the whole powder, read from a million sizes instead of a photo's hundred."""
    rng = np.random.default_rng(12345)
    return percentile(rng.lognormal(np.log(MEDIAN), SPREAD, 1_000_000), percent, weighting)


def coverage(
    particles: int, percent: float, weighting: Weighting, samples: int = SAMPLES
) -> tuple[float, float]:
    """How often the truth lies within ± and within 2 x ±. An honest ± gives about 68% and 95%."""
    truth = true_d_value(percent, weighting)
    rng = np.random.default_rng(particles)
    distances = []  # from the truth, counted in ±
    for _ in range(samples):
        sizes = rng.lognormal(np.log(MEDIAN), SPREAD, particles)
        plus_minus = percentile_uncertainty(sizes, percent, weighting).total
        distances.append(abs(percentile(sizes, percent, weighting) - truth) / plus_minus)
    within = np.array(distances)
    return float(np.mean(within <= 1)), float(np.mean(within <= 2))


def print_coverage_table() -> None:
    print("| Particles | " + " | ".join(f"{w} D{p}" for w in WEIGHTINGS for p in PERCENTS) + " |")
    print("|---|" + "---|" * (len(WEIGHTINGS) * len(PERCENTS)))
    for particles in SAMPLE_SIZES:
        cells = []
        for weighting in WEIGHTINGS:
            for percent in PERCENTS:
                once, twice = coverage(particles, percent, weighting)
                cells.append(f"{once:.0%} / {twice:.0%}")
        print(f"| {particles} | " + " | ".join(cells) + " |")


def save_picture(pairs: dict[str, list[SizePair]]) -> None:
    """One dot per photo: D50 by hand against D50 measured. On the line, both are the same."""
    figure = Figure(figsize=(9, 4.6), layout="constrained")
    axes = figure.subplots(1, len(pairs), sharex=True, sharey=True)
    for plot, (name, photos) in zip(axes, pairs.items(), strict=True):
        _draw_agreement(plot, name, photos)
    axes[0].set_ylabel("D50 measured (pixels)")
    PICTURE.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(PICTURE, dpi=150)


def _draw_agreement(plot: Axes, name: str, photos: list[SizePair]) -> None:
    d50 = [(np.median(true), np.median(found)) for found, true in photos if found.size]
    by_hand, measured = np.array(d50).T
    ends = np.array([15, 300])
    plot.fill_between(ends, ends * 0.9, ends * 1.1, color=GRID, linewidth=0)
    plot.plot(ends, ends, color=GRAY, linewidth=1)
    plot.scatter(by_hand, measured, s=55, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)
    close = np.count_nonzero(np.abs(measured / by_hand - 1) <= 0.1)
    plot.set_title(f"{name}: {close} of {len(d50)} photos within 10%", loc="left", fontsize=11)
    plot.set(xscale="log", yscale="log", xlim=ends, ylim=ends, aspect="equal")
    for axis in (plot.xaxis, plot.yaxis):
        axis.set_major_formatter(ScalarFormatter())
        axis.set_minor_formatter(NullFormatter())
        axis.set_ticks([20, 50, 100, 200])
    plot.set_xlabel("D50 by hand (pixels)")
    plot.spines[["top", "right"]].set_visible(False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="the folder with data.yaml in it")
    args = parser.parse_args()

    backends: dict[str, Backend] = {"Classical, tuned": TUNED, "YOLOv8-seg": YoloBackend.load()}
    pairs: dict[str, list[SizePair]] = {name: [] for name in backends}
    for photo in load_dataset(args.folder, "valid"):
        true_sizes = counted_diameters(photo.labels, MIN_DIAMETER)
        for name, backend in backends.items():
            found_sizes = counted_diameters(backend.segment(photo.image), MIN_DIAMETER)
            pairs[name].append((found_sizes, true_sizes))
    for name, photos in pairs.items():
        print(f"{name}, true/found per photo:", [(t.size, f.size) for f, t in photos])

    print_photo_table(pairs)
    print("\nHow often the truth lies within ± / within 2 x ± (should be 68% / 95%)\n")
    print_coverage_table()
    save_picture(pairs)
    print(f"\nSaved {PICTURE}")


if __name__ == "__main__":
    main()
