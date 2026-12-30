import numpy as np


def calculate_statistics(measurements, calibrated=False):
    key = "diameter_um" if calibrated else "diameter_px"

    diameters = np.array([
        particle[key]
        for particle in measurements
        if particle[key] is not None
        and np.isfinite(particle[key])
        and particle[key] > 0
    ], dtype=float)

    if diameters.size == 0:
        return {}

    d10, d50, d90 = np.percentile(diameters, [10, 50, 90])

    return {
        "count": int(diameters.size),
        "mean": float(np.mean(diameters)),
        "median": float(np.median(diameters)),
        "minimum": float(np.min(diameters)),
        "maximum": float(np.max(diameters)),
        "std_dev": float(np.std(diameters)),
        "d10": float(d10),
        "d50": float(d50),
        "d90": float(d90),
        "span": float((d90 - d10) / d50),
        "unit": "µm" if calibrated else "px"
    }


def cumulative_distribution(diameters):
    values = np.asarray(diameters, dtype=float)
    values = values[np.isfinite(values) & (values > 0)]

    if values.size == 0:
        return np.array([]), np.array([])

    sizes, counts = np.unique(values, return_counts=True)

    cumulative = np.cumsum(counts) / values.size * 100

    return sizes, cumulative


if __name__ == "__main__":
    samples = [
        {"diameter_px": d}
        for d in [60, 90, 120, 150, 180]
    ]

    stats = calculate_statistics(samples)

    for key, value in stats.items():
        if isinstance(value, float):
            print(f"{key}: {value:.2f}")
        else:
            print(f"{key}: {value}")

    assert np.isclose(stats["d10"], 72)
    assert np.isclose(stats["d50"], 120)
    assert np.isclose(stats["d90"], 168)
    assert np.isclose(stats["span"], 0.8)

    sizes, cumulative = cumulative_distribution(
        [60, 90, 120, 150, 180]
    )

    assert np.isclose(cumulative[-1], 100)
    assert calculate_statistics([]) == {}

    print("\nAll statistical tests passed!")