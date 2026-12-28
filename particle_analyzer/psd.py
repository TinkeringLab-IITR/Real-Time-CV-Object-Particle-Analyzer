"""Step 4: Particle Size Distribution (PSD) statistics.

Labs report distributions on different "bases":
  number : every particle counts once
  area   : each particle is weighted by d^2
  volume : each particle is weighted by d^3
"""
import numpy as np

_POWER = {"number": 0, "area": 2, "volume": 3}


def _weights(d: np.ndarray, basis: str) -> np.ndarray:
    return d.astype(float) ** _POWER[basis]


def cumulative_curve(d, basis: str = "number"):
    """Sorted diameters, and the % of the distribution that lies below each one."""
    d = np.sort(np.asarray(d, float))
    if d.size == 0:
        return d, np.array([], dtype=float)
    w = _weights(d, basis)
    total = w.sum()
    if total == 0:
        return d, np.zeros_like(d)
    # a particle sits at the MIDDLE of its own slice, so number-based D50 equals the ordinary median
    cum = (np.cumsum(w) - w / 2) / total * 100.0
    return d, cum


def percentile(d, q: float, basis: str = "number") -> float:
    """D_q: the diameter below which q % of the distribution lies."""
    d_sorted, cum = cumulative_curve(d, basis)
    if d_sorted.size == 0:
        return 0.0
    return float(np.interp(q, cum, d_sorted))


def summarize(d, basis: str = "number") -> dict:
    d = np.asarray(d, float)
    if d.size == 0:
        return {}
    d10, d50, d90 = (percentile(d, q, basis) for q in (10, 50, 90))
    return {
        "count": int(d.size),
        "mean": float(d.mean()),                      # mean/std/min/max are always per particle
        "std": float(d.std(ddof=1)) if d.size > 1 else 0.0,
        "min": float(d.min()),
        "max": float(d.max()),
        "D10": d10,
        "D50": d50,
        "D90": d90,
        "span": (d90 - d10) / d50 if d50 > 0 else 0.0,  # width of the distribution relative to its middle
        "basis": basis,
    }


def histogram(d, bins: int = 20, basis: str = "number"):
    """Bin edges, and the % of the distribution that falls in each bin."""
    d = np.asarray(d, float)
    if d.size == 0:
        return np.array([], dtype=float), np.array([], dtype=float)
    counts, edges = np.histogram(d, bins=bins, weights=_weights(d, basis))
    total = counts.sum()
    pct = counts / total * 100.0 if total > 0 else np.zeros_like(counts, dtype=float)
    return edges, pct