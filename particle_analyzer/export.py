"""The table with every particle, for the page and as a CSV file."""

import pandas as pd

from particle_analyzer.calibration import Calibration
from particle_analyzer.measurement import Measurement


def particle_table(particles: list[Measurement], calibration: Calibration | None) -> pd.DataFrame:
    """One row per particle. Sizes in µm if the scale is known, otherwise in pixels.

    The position stays in pixels, because it is there to find the particle in the photo again.
    """
    unit = "µm" if calibration else "px"
    scale = calibration.microns_per_pixel if calibration else 1.0
    columns = {
        "Particle": [p.label for p in particles],
        "Center x (px)": [p.x for p in particles],
        "Center y (px)": [p.y for p in particles],
        f"Diameter ({unit})": [p.diameter * scale for p in particles],
        f"Length ({unit})": [p.length * scale for p in particles],
        f"Width ({unit})": [p.width * scale for p in particles],
        f"Area ({unit}²)": [p.area * scale**2 for p in particles],
        "Aspect ratio": [p.aspect_ratio for p in particles],
        "Circularity": [p.circularity for p in particles],
    }
    return pd.DataFrame(columns)


def to_csv(table: pd.DataFrame) -> bytes:
    """Six digits that matter, whatever the scale: 0.00123457 as well as 123.457.

    A fixed number of decimals would turn small sizes in µm into 0.001 or even 0.000.
    """
    text = table.to_csv(index=False, float_format="%.6g", lineterminator="\r\n")
    # utf-8-sig starts the file with an invisible mark, without which Excel shows Âµm for µm.
    return text.encode("utf-8-sig")
