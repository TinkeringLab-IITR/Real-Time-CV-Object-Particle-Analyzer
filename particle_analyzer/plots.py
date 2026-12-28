"""Plotly figure: histogram and cumulative curve on one chart."""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .psd import cumulative_curve, histogram, percentile


def psd_figure(d, unit: str = "px", basis: str = "number", bins: int = 20):
    d = np.asarray(d, float)
    fig = make_subplots(specs=[[{"secondary_y": True}]])     # two y axes sharing one x axis

    if d.size == 0:
        fig.update_layout(
            title="Particle size distribution (no particles detected)",
            xaxis_title=f"Equivalent diameter ({unit})",
        )
        return fig

    edges, pct = histogram(d, bins, basis)
    centres = (edges[:-1] + edges[1:]) / 2
    fig.add_bar(
        x=centres,
        y=pct,
        width=np.diff(edges) * 0.95,
        name="Histogram",
        secondary_y=False,
    )

    ds, cum = cumulative_curve(d, basis)
    fig.add_scatter(
        x=ds,
        y=cum,
        mode="lines",
        name="Cumulative (% smaller)",
        line=dict(width=3),
        secondary_y=True,
    )

    for q in (10, 50, 90):
        fig.add_vline(
            x=percentile(d, q, basis),
            line_dash="dot",
            line_color="grey",
            annotation_text=f"D{q}",
            annotation_position="top",
        )

    fig.update_xaxes(title_text=f"Equivalent diameter ({unit})")
    fig.update_yaxes(title_text=f"% in bin ({basis} basis)", secondary_y=False)
    fig.update_yaxes(title_text="Cumulative % smaller", range=[0, 100], secondary_y=True)
    fig.update_layout(
        title="Particle size distribution",
        legend=dict(orientation="h", y=-0.2),
    )
    return fig