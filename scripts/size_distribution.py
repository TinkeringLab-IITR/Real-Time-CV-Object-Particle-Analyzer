"""The whole pipeline, from image to size distribution in µm, on images with known answers.

Prints the tables used in docs/WALKTHROUGH.md. Run from the project folder:

    python -m scripts.size_distribution
"""

import numpy as np

from particle_analyzer.calibration import Calibration
from particle_analyzer.distribution import percentile_uncertainty, summarize
from particle_analyzer.measurement import measure_particles
from particle_analyzer.preprocessing import make_mask
from particle_analyzer.segmentation import split_touching
from particle_analyzer.synthetic import SyntheticSettings, make_image

TRUE_SCALE = 0.5  # µm per pixel, as if read from a stage micrometer
IMAGES = 10
SCENE = SyntheticSettings(particle_count=60, median_diameter=30, size_spread=0.35, min_gap=0)


def measure_all() -> tuple[np.ndarray, np.ndarray]:
    """True and measured diameters in pixels, over all images."""
    true, found = [], []
    for seed in range(IMAGES):
        result = make_image(SCENE, seed=seed)
        true += [particle.diameter for particle in result.particles]
        found += [m.diameter for m in measure_particles(split_touching(make_mask(result.image)))]
    return np.array(true), np.array(found)


def compare_with_truth(true_px: np.ndarray, found_px: np.ndarray) -> None:
    # The user reads a 100 µm scale bar as 200 pixels long, each end within a pixel.
    calibration = Calibration.from_scale_bar(bar_pixels=200, bar_microns=100)
    true_um = true_px * TRUE_SCALE
    found_um = calibration.length(found_px)
    print(f"{len(true_um)} true particles, {len(found_um)} found.")
    print(f"Scale uncertainty from reading the bar: ±{calibration.relative_uncertainty:.1%}\n")
    print("| Weighting | Value | True | Measured | ± sampling | ± scale | Error |")
    print("|---|---|---|---|---|---|---|")
    for weighting in ("number", "volume"):
        truth, measured = summarize(true_um, weighting), summarize(found_um, weighting)
        for name, percent in (("D10", 10), ("D50", 50), ("D90", 90)):
            uncertainty = percentile_uncertainty(
                found_um, percent, weighting, calibration.relative_uncertainty
            )
            t, m = getattr(truth, name.lower()), getattr(measured, name.lower())
            print(
                f"| {weighting} | {name} | {t:.2f} µm | {m:.2f} µm | {uncertainty.sampling:.2f} "
                f"| {uncertainty.scale:.2f} | {m / t - 1:+.1%} |"
            )
        print(
            f"| {weighting} | span | {truth.span:.3f} | {measured.span:.3f} | | "
            f"| {measured.span / truth.span - 1:+.1%} |"
        )


def uncertainty_against_count(found_px: np.ndarray) -> None:
    """How the sampling uncertainty of D50 falls as more particles are measured."""
    print("\n| Particles | Number D50 ± | Volume D50 ± |")
    print("|---|---|---|")
    rng = np.random.default_rng(0)
    for count in (25, 100, 400):
        sample = rng.choice(found_px, size=count, replace=False) * TRUE_SCALE
        relative = []
        for weighting in ("number", "volume"):
            d50 = summarize(sample, weighting).d50
            relative.append(percentile_uncertainty(sample, 50, weighting).sampling / d50)
        print(f"| {count} | {relative[0]:.1%} | {relative[1]:.1%} |")


if __name__ == "__main__":
    true_px, found_px = measure_all()
    compare_with_truth(true_px, found_px)
    uncertainty_against_count(found_px)
