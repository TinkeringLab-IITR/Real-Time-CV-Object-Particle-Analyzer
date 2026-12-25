import numpy as np
import pandas as pd
from skimage.measure import regionprops


def measure_particles(labels):
    """
    labels: label image. 0 or 1 = background, -1 = watershed boundary, 2.. = particles.
    Returns one row per particle, all values in pixels.
    """
    lab = labels.copy()
    lab[lab <= 1] = 0                         # regionprops ignores 0

    rows = []
    for r in regionprops(lab):
        major = r.axis_major_length
        minor = r.axis_minor_length
        rows.append({
            "particle_id": r.label,
            "area_px": r.area,
            "ecd_px": np.sqrt(4 * r.area / np.pi),
            "major_axis_px": major,
            "minor_axis_px": minor,
            "aspect_ratio": major / minor if minor > 0 else np.nan,
            "perimeter_px": r.perimeter,
            # 1.0 = perfect circle; capped because pixel outlines can push small particles above 1
            "circularity": min(1.0, 4 * np.pi * r.area / r.perimeter ** 2) if r.perimeter > 0 else np.nan,
            "centroid_x": r.centroid[1],      # centroid is (row, col) = (y, x)
            "centroid_y": r.centroid[0],
        })
    return pd.DataFrame(rows)