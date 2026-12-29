"""Session 9: size distribution of one image -> printed statistics, two CSV files and an interactive chart."""
import sys
import pathlib
import webbrowser

import cv2

from particle_analyzer import Config, analyze
from particle_analyzer.measure import size_column
from particle_analyzer.plots import psd_figure
from particle_analyzer.psd import summarize
from particle_analyzer.report import particles_csv, summary_csv

path = sys.argv[1] if len(sys.argv) > 1 else "samples/06_bimodal_sizes.png"
um_per_px = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5

img = cv2.imread(path)
if img is None:
    raise SystemExit(f"Could not read {path}")

result = analyze(img, Config(um_per_px=um_per_px, unit="um"))
if result.table.empty:
    raise SystemExit("No particles found")
diameters = result.table[size_column(result.cfg)].to_numpy()

print(f"{len(diameters)} particles")
for basis in ("number", "area", "volume"):
    s = summarize(diameters, basis)
    print(f"{basis:7s} D10 {s['D10']:6.2f}   D50 {s['D50']:6.2f}   D90 {s['D90']:6.2f}   span {s['span']:.2f}  (um)")

out = pathlib.Path("results")
out.mkdir(exist_ok=True)
(out / "09_particles.csv").write_bytes(particles_csv(result.table))
(out / "09_summary.csv").write_bytes(summary_csv(result.table, result.cfg))
chart = out / "09_psd.html"
psd_figure(diameters, "um", "number", bins=20).write_html(chart)
webbrowser.open(chart.resolve().as_uri())