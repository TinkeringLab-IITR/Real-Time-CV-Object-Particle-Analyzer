"""The size distribution as a picture: a histogram, and the cumulative curve below it.

The two share the size axis, so a bar and the part of the curve that belongs to it are above each
other. They are not drawn into one plot with a second axis on the right, because then it is easy to
read a value from the wrong axis.
"""

import math

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from particle_analyzer.distribution import (
    SizeSummary,
    Weighting,
    cumulative_curve,
    histogram,
    summarize,
)

BLUE = "#257de0"
GRID = "#e7e7e7"
SHARE_OF = {"number": "particles", "volume": "volume"}


def size_text(value: float, digits: int = 3) -> str:
    """Three digits that matter: 0.123, 1.23, 12.3, 123, 1,234. More would pretend to be exact."""
    # Written as 1.00e+01, the exponent already belongs to the rounded number: 9.996 becomes 10.0.
    exponent = int(f"{value:.{digits - 1}e}".split("e")[1])
    decimals = max(0, digits - 1 - exponent) if value > 0 else 0
    return f"{value:,.{decimals}f}"


def bin_count(particles: int) -> int:
    """More particles allow finer bins. The square root is a common rule; 5 to 25 stays readable."""
    return min(25, max(5, round(math.sqrt(particles))))


def distribution_figure(diameters: np.ndarray, weighting: Weighting, unit: str) -> go.Figure:
    figure = make_subplots(rows=2, shared_xaxes=True, vertical_spacing=0.08)
    _add_histogram(figure, diameters, weighting, unit)
    _add_cumulative_curve(figure, diameters, weighting, unit)
    _add_d_values(figure, summarize(diameters, weighting), unit)

    # A log axis, because the bins grow by the same factor each time (see distribution.histogram).
    # Label every 1, 2, 3 ... 9 if the sizes span less than a factor of 10, else only 1, 2 and 5.
    ticks = "D1" if max(diameters) < 10 * min(diameters) else "D2"
    figure.update_xaxes(type="log", showgrid=False, tickformat="~r", dtick=ticks)
    figure.update_xaxes(title=f"Particle diameter ({unit})", row=2)
    figure.update_yaxes(gridcolor=GRID, rangemode="tozero", ticksuffix="%")
    figure.update_yaxes(title=f"Share of {SHARE_OF[weighting]}", row=1)
    figure.update_yaxes(title=f"Share of {SHARE_OF[weighting]}<br>up to this size", row=2)
    figure.update_yaxes(range=[0, 104], tickvals=[0, 25, 50, 75, 100], row=2)
    figure.update_layout(showlegend=False, height=520, margin={"l": 10, "r": 10, "t": 20, "b": 10})
    return figure


def _add_histogram(figure: go.Figure, diameters, weighting: Weighting, unit: str) -> None:
    bars = histogram(diameters, bin_count(len(diameters)), weighting)
    left, right = bars.edges[:-1], bars.edges[1:]
    figure.add_bar(
        x=(left + right) / 2,
        width=right - left,  # every bar reaches exactly from one bin edge to the next
        y=bars.percent,
        customdata=[[size_text(a), size_text(b)] for a, b in zip(left, right, strict=True)],
        hovertemplate=(
            f"%{{customdata[0]}} to %{{customdata[1]}} {unit}<br>%{{y:.1f}}% of the "
            f"{SHARE_OF[weighting]}<extra></extra>"
        ),
        marker={"color": BLUE, "line": {"color": "white", "width": 2}},
        row=1,
        col=1,
    )


def _add_cumulative_curve(figure: go.Figure, diameters, weighting: Weighting, unit: str) -> None:
    sizes, percent = cumulative_curve(diameters, weighting)
    figure.add_scatter(
        x=sizes,
        y=percent,
        customdata=[size_text(size) for size in sizes],
        hovertemplate=(
            f"%{{y:.1f}}% of the {SHARE_OF[weighting]}<br>"
            f"up to %{{customdata}} {unit}<extra></extra>"
        ),
        mode="lines",
        line={"color": BLUE, "width": 2, "shape": "hv"},  # a staircase: one step per particle
        row=2,
        col=1,
    )


def _add_d_values(figure: go.Figure, summary: SizeSummary, unit: str) -> None:
    """Points on the curve, with their names. 10, 50 and 90% are far enough apart."""
    values = {"D10": (summary.d10, 10), "D50": (summary.d50, 50), "D90": (summary.d90, 90)}
    figure.add_scatter(
        x=[size for size, _ in values.values()],
        y=[percent for _, percent in values.values()],
        text=[f"{name}  {size_text(size)} {unit}  " for name, (size, _) in values.items()],
        textposition="middle left",
        cliponaxis=False,
        hoverinfo="skip",
        mode="markers+text",
        marker={"color": BLUE, "size": 10, "line": {"color": "white", "width": 2}},
        row=2,
        col=1,
    )


def convergence_figure(totals: list[int], d50: list[float], unit: str) -> go.Figure:
    """D50 after each counted frame, against the number of particles measured until then."""
    figure = go.Figure()
    figure.add_scatter(
        x=totals,
        y=d50,
        customdata=[size_text(value) for value in d50],
        hovertemplate=f"D50 after %{{x}} particles<br>%{{customdata}} {unit}<extra></extra>",
        mode="lines+markers",
        line={"color": BLUE, "width": 2},
        marker={"color": BLUE, "size": 8},
    )
    # From zero, so that a tiny wobble doesn't look like a jump.
    figure.update_yaxes(title=f"D50 ({unit})", rangemode="tozero", gridcolor=GRID)
    figure.update_xaxes(title="Particles measured so far", rangemode="tozero", showgrid=False)
    figure.update_layout(showlegend=False, height=300, margin={"l": 10, "r": 10, "t": 20, "b": 10})
    return figure
