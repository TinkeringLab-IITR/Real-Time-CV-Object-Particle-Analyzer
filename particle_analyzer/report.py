"""One A4 page with everything about a measurement: picture, chart, numbers and settings.

Drawn with matplotlib, which writes PDF files by itself. (Plotly, which draws the charts in the app,
needs a whole Chrome browser for that.) Positions on the page are fractions: (0, 0) is the bottom
left corner of the paper and (1, 1) the top right one.
"""

import io
import textwrap
from dataclasses import dataclass
from datetime import datetime

import cv2
import matplotlib
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, NullFormatter

from particle_analyzer.charts import BLUE, GRID, SHARE_OF, bin_count, size_text
from particle_analyzer.distribution import (
    ENOUGH_FOR_VOLUME_D90,
    FEW_PARTICLES,
    VOLUME_D90_NOTE,
    Weighting,
    cumulative_curve,
    histogram,
    percentile_uncertainty,
    summarize,
)

A4_INCHES = (8.27, 11.69)
LEFT, RIGHT = 0.08, 0.92  # the margins
LINE = 0.018  # from one line of text to the next
GRAY = "#5f6368"
PICTURE_PIXELS = 1600  # the longer side. Sharp in print, and the file stays below about 5 MB

UNCERTAINTY_NOTE = (
    "± is one standard deviation. It covers how many particles were measured and how well the "
    "scale is known. It does not cover particles that were missed or outlined wrongly: compare the "
    "outlines with the photo."
)


@dataclass(frozen=True)
class Report:
    source: str  # the name of the photo or video
    picture: np.ndarray  # RGB, with the outlines drawn in
    sizes: np.ndarray  # diameters, in `unit`
    unit: str
    weighting: Weighting  # for the chart. The table always has both
    scale_uncertainty: float  # relative, as in Calibration
    counts: dict[str, int]  # like {"Particles measured": 66}
    settings: dict[str, str]  # like {"Method": "Classical"}
    created: datetime


# The font comes with matplotlib, so the page looks the same on every computer. 42 stores it as it
# is, so that text in the PDF can be searched and copied.
STYLE = {"font.family": "DejaVu Sans", "pdf.fonttype": 42}


def make_pdf(report: Report) -> bytes:
    with matplotlib.rc_context(STYLE):
        figure = _draw_page(report)
        file = io.BytesIO()
        title = f"Particle sizes: {report.source}"
        figure.savefig(file, format="pdf", metadata={"Title": title})
    return file.getvalue()


def _draw_page(report: Report) -> Figure:
    # Figure and not pyplot: pyplot remembers every figure in one shared place, which leaks memory
    # and goes wrong when two visitors make a report at the same time.
    figure = Figure(figsize=A4_INCHES)
    _write(figure, LEFT, 0.962, "Particle size report", size=18, weight="bold")
    created = f"{report.created.day} {report.created:%B %Y, %H:%M}"
    _write(figure, LEFT, 0.932, f"{_shorten(report.source, 70)}  ·  {created}", size=9, color=GRAY)

    _add_picture(figure, report.picture)
    _add_charts(figure, report)
    _add_table(figure, report)
    _add_settings(figure, report)
    note = UNCERTAINTY_NOTE
    if len(report.sizes) < ENOUGH_FOR_VOLUME_D90:
        note = f"{note} {VOLUME_D90_NOTE}"
    if len(report.sizes) < FEW_PARTICLES:
        note = f"Only {len(report.sizes)} particles: measure more of the same sample. {note}"
    _write(figure, LEFT, 0.082, textwrap.fill(note, 118), size=7.5, color=GRAY)
    _write(figure, LEFT, 0.028, "Made with Particle Size Analyzer", size=7.5, color=GRAY)
    return figure


def _write(figure: Figure, x: float, y: float, text: str, size: float = 10, **style) -> None:
    # parse_math=False: otherwise a file called "$a$.png" would be set as a formula.
    figure.text(x, y, text, fontsize=size, va="top", parse_math=False, **style)


def _shorten(text: str, longest: int) -> str:
    return text if len(text) <= longest else text[: longest - 1] + "…"


def _add_picture(figure: Figure, picture: np.ndarray) -> None:
    height, width = picture.shape[:2]
    scale = PICTURE_PIXELS / max(height, width)
    if scale < 1:
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        picture = cv2.resize(picture, size, interpolation=cv2.INTER_AREA)
    axes = figure.add_axes((LEFT, 0.595, RIGHT - LEFT, 0.31))
    axes.imshow(picture)  # keeps the proportions, and centres the photo in this box
    axes.axis("off")
    caption = "Blue: measured. Orange: left out, because it is cut off by the edge or too small."
    _write(figure, LEFT, 0.585, caption, size=8, color=GRAY)


def _add_charts(figure: Figure, report: Report) -> None:
    """The same two charts as in the app: histogram, and cumulative curve with the D values."""
    share = SHARE_OF[report.weighting]
    left = figure.add_axes((LEFT + 0.05, 0.375, 0.34, 0.165))
    right = figure.add_axes((LEFT + 0.50, 0.375, 0.34, 0.165))

    bars = histogram(report.sizes, bin_count(len(report.sizes)), report.weighting)
    left.bar(
        bars.edges[:-1],
        bars.percent,
        width=np.diff(bars.edges),
        align="edge",
        color=BLUE,
        edgecolor="white",
        linewidth=0.8,
    )
    _style_axes(left, f"Share of {share} (%)", report)

    sizes, percent = cumulative_curve(report.sizes, report.weighting)
    right.step(sizes, percent, where="post", color=BLUE, linewidth=1.5)
    summary = summarize(report.sizes, report.weighting)
    for name, size, height in (
        ("D10", summary.d10, 10),
        ("D50", summary.d50, 50),
        ("D90", summary.d90, 90),
    ):
        right.plot(size, height, "o", color=BLUE, markeredgecolor="white", markersize=7)
        right.annotate(
            name, (size, height), (-7, 0), textcoords="offset points", ha="right", va="center"
        )
    right.set_ylim(0, 104)
    _style_axes(right, f"Share of {share} up to this size (%)", report)


def _style_axes(axes: Axes, y_label: str, report: Report) -> None:
    axes.set_xscale("log")  # because the bins grow by the same factor each time
    smallest, largest = min(report.sizes) * 0.9, max(report.sizes) * 1.1
    axes.set_xlim(smallest, largest)
    axes.set_xticks(_ticks(smallest, largest))
    axes.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axes.xaxis.set_minor_formatter(NullFormatter())
    axes.set_xlabel(f"Particle diameter ({report.unit})", fontsize=8)
    axes.set_ylabel(y_label, fontsize=8)
    axes.tick_params(labelsize=8)
    axes.grid(axis="y", color=GRID)
    axes.set_axisbelow(True)
    axes.spines[["top", "right"]].set_visible(False)


def _ticks(smallest: float, largest: float) -> np.ndarray:
    """About five round numbers, evenly spread over a log axis: 5, 10, 20, 50 ..."""
    ideal = np.geomspace(smallest, largest, 7)[1:-1]
    steps = np.array([1, 1.5, 2, 3, 4, 5, 6, 8, 10])
    power = 10.0 ** np.floor(np.log10(ideal))
    nearest = np.abs(ideal[:, None] / power[:, None] - steps).argmin(axis=1)
    return np.unique(np.round(steps[nearest] * power, 12))


def _add_table(figure: Figure, report: Report) -> None:
    """By number and by volume next to each other, so that nobody has to ask which one it is."""
    columns = (LEFT, 0.16, 0.35)
    y = 0.31
    for x, heading in zip(columns, ("", "By number", "By volume"), strict=True):
        _write(figure, x, y, heading, weight="bold")
    for name, *values in _table_rows(report):
        y -= LINE
        for x, text in zip(columns, (name, *values), strict=True):
            _write(figure, x, y, text, size=9)


def _table_rows(report: Report) -> list[tuple[str, str, str]]:
    summaries = [summarize(report.sizes, weighting) for weighting in ("number", "volume")]
    rows = []
    for percent in (10, 50, 90):
        cells = []
        for summary in summaries:
            value = {10: summary.d10, 50: summary.d50, 90: summary.d90}[percent]
            uncertainty = percentile_uncertainty(
                report.sizes, percent, summary.weighting, report.scale_uncertainty
            )
            plus_minus = size_text(uncertainty.total, 2)
            cells.append(f"{size_text(value)} ± {plus_minus} {report.unit}")
        rows.append((f"D{percent}", *cells))
    rows.append(("Mean", *(f"{size_text(s.mean)} {report.unit}" for s in summaries)))
    rows.append(("Span", *(f"{s.span:.2f}" for s in summaries)))
    return rows


def _add_settings(figure: Figure, report: Report) -> None:
    """Counts and settings: what somebody needs to get the same result again."""
    y = 0.31
    _write(figure, 0.58, y, "Measurement", weight="bold")
    lines = {name: str(count) for name, count in report.counts.items()} | report.settings
    for name, value in lines.items():
        wrapped = textwrap.wrap(f"{name}: {value}", 50) or [""]
        for line in wrapped:
            y -= LINE
            _write(figure, 0.58, y, line, size=8)
