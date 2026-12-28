"""The parts of the page below the picture: counts, charts, table and downloads.

A photo and a video end in the same thing, a list of sizes, so both pages use these.
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from particle_analyzer.analysis import Analysis
from particle_analyzer.calibration import Calibration
from particle_analyzer.charts import distribution_figure, size_text
from particle_analyzer.distribution import (
    ENOUGH_FOR_VOLUME_D90,
    FEW_PARTICLES,
    VOLUME_D90_NOTE,
    Uncertainty,
    Weighting,
    percentile_uncertainty,
    summarize,
)
from particle_analyzer.export import to_csv
from particle_analyzer.report import Report, make_pdf

INDIA = timezone(timedelta(hours=5, minutes=30))  # servers run on UTC, the date is for people


def count_particles(analysis: Analysis) -> dict[str, int]:
    return {
        "Particles measured": len(analysis.particles),
        "Cut off by the edge": analysis.cut_off_count,
        "Too small": analysis.too_small_count,
    }


def show_counts(counts: dict[str, int]) -> None:
    for column, (name, count) in zip(st.columns(len(counts)), counts.items(), strict=True):
        column.metric(name, count)


@st.cache_data(max_entries=20, show_spinner=False)
def d_value_uncertainties(
    sizes: np.ndarray, weighting: str, scale_uncertainty: float
) -> dict[int, Uncertainty]:
    return {
        percent: percentile_uncertainty(sizes, percent, weighting, scale_uncertainty)
        for percent in (10, 50, 90)
    }


def show_distribution(sizes: np.ndarray, calibration: Calibration | None) -> Weighting:
    """Returns what was chosen under "Weigh by", so that the report shows the same charts."""
    unit = "µm" if calibration else "px"
    st.header("Size distribution")
    weighting = st.radio(
        "Weigh by",
        ["number", "volume"],
        horizontal=True,
        help="Number: every particle counts once. Volume: large particles count more, like their "
        "share of the material. Compare with laser diffraction results by volume.",
    )
    summary = summarize(sizes, weighting)
    scale_uncertainty = calibration.relative_uncertainty if calibration else 0.0
    uncertainties = d_value_uncertainties(sizes, weighting, scale_uncertainty)

    *d_columns, mean_column, span_column = st.columns(5)
    d_values = {10: summary.d10, 50: summary.d50, 90: summary.d90}
    for column, (percent, value) in zip(d_columns, d_values.items(), strict=True):
        column.metric(f"D{percent}", f"{size_text(value)} {unit}")
        column.caption(f"± {size_text(uncertainties[percent].total, 2)} {unit}")
    mean_column.metric("Mean", f"{size_text(summary.mean)} {unit}")
    span_column.metric(
        "Span", f"{summary.span:.2f}", help="(D90 - D10) / D50: how wide the distribution is."
    )
    st.plotly_chart(distribution_figure(sizes, weighting, unit), key="distribution")
    d50 = uncertainties[50]
    st.caption(
        f"± is one standard deviation. For D50, measuring only {summary.count} particles gives "
        f"± {size_text(d50.sampling, 2)} {unit}, and the scale ± {size_text(d50.scale, 2)} {unit}. "
        "Particles that were missed or outlined wrongly are not included, so check the picture."
    )
    if weighting == "volume" and summary.count < ENOUGH_FOR_VOLUME_D90:
        st.caption(VOLUME_D90_NOTE)
    if summary.count < FEW_PARTICLES:
        st.warning(f"Only {summary.count} particles. Measure more photos of the same sample.")
    return weighting


def describe_scale(calibration: Calibration | None) -> str:
    if calibration is None:
        return "unknown, so sizes are in pixels"
    percent = 100 * calibration.relative_uncertainty
    return f"{calibration.microns_per_pixel:.4g} µm per pixel ± {percent:.2g}%"


def make_report(
    source: str,
    picture: np.ndarray,
    sizes: np.ndarray,
    calibration: Calibration | None,
    weighting: Weighting,
    counts: dict[str, int],
    settings: dict[str, str],
) -> Report:
    return Report(
        source=source,
        picture=picture,
        sizes=sizes,
        unit="µm" if calibration else "px",
        weighting=weighting,
        scale_uncertainty=calibration.relative_uncertainty if calibration else 0.0,
        counts=counts,
        settings=settings | {"Scale": describe_scale(calibration)},
        created=datetime.now(INDIA),
    )


def show_table_and_downloads(table: pd.DataFrame, report: Report) -> None:
    with st.expander("Every particle"):
        # Six digits that matter, as in the CSV. Three decimals would show small areas in µm² as 0.
        decimals = st.column_config.NumberColumn(format="%.6g")
        columns = dict.fromkeys(table.select_dtypes("float"), decimals)
        st.dataframe(table, hide_index=True, column_config=columns)

    name = Path(report.source.removeprefix("Example: ")).stem  # "photo", without ".png"
    csv_column, pdf_column = st.columns(2)
    csv_column.download_button(
        "Download every particle (CSV)",
        to_csv(table),
        f"{name}-particles.csv",
        "text/csv",
        on_click="ignore",  # nothing on the page changes, so don't run it all again
        width="stretch",
    )
    pdf_column.download_button(
        "Download the report (PDF)",
        # A function, not the file: the PDF takes about a second, so it is only made on a click.
        lambda: make_pdf(report),
        f"{name}-report.pdf",
        "application/pdf",
        on_click="ignore",
        width="stretch",
    )
