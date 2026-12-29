"""CSV exports: one file per particle, and one summary of the distribution."""
import pandas as pd

from .config import Config
from .measure import size_column
from .psd import summarize


def particles_csv(table: pd.DataFrame) -> bytes:
    return table.to_csv(index=False).encode("utf-8")


def summary_csv(table: pd.DataFrame, cfg: Config) -> bytes:
    col = size_column(cfg)
    rows = []
    for basis in ("number", "area", "volume"):
        s = summarize(table[col].to_numpy(), basis) if len(table) else {}
        if s:
            s.pop("basis")
            rows.append({"basis": basis, "unit": cfg.unit, "um_per_px": cfg.um_per_px,
                         **{k: round(v, 4) for k, v in s.items()}})
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")