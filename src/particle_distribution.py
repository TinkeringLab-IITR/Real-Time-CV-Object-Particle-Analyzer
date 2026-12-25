import numpy as np


def psd_stats(sizes):
    """Count-weighted size statistics for a list of particle sizes."""
    s = np.asarray(sizes, dtype=float)
    s = s[~np.isnan(s)]
    if len(s) == 0:
        return {"count": 0}
    return {
        "count": len(s),
        "mean": s.mean(),
        "median": np.median(s),
        "std": s.std(ddof=1) if len(s) > 1 else 0.0,
        "min": s.min(),
        "max": s.max(),
        "D10": np.percentile(s, 10),
        "D50": np.percentile(s, 50),
        "D90": np.percentile(s, 90),
    }