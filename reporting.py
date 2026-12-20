"""Standalone printable report. No external resources or scripts."""
from base64 import b64encode
from datetime import datetime
from html import escape
import cv2 as cv


def report(folder, raw, metadata, shapes):
    def uri(data):
        return "data:image/png;base64,"+b64encode(data).decode("ascii")

    rows = "".join(
        f"<tr><td>{s.uid}</td><td>{s.sides[0]:.2f}</td><td>{s.sides[1]:.2f}</td>"
        f"<td>{s.area:.2f}</td><td>{s.diameter:.2f}</td><td>{s.circularity:.3f}</td>"
        f"<td>{s.sides[0]/s.sides[1]:.2f}</td></tr>"
        for s in shapes if not s.reason)
    chart = folder/"distribution.png"
    graph = f'<img class="plot" src="{uri(chart.read_bytes())}">' if chart.exists() else ""
    source = escape(metadata["source"])
    quality = escape(metadata["calibration"])
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>Measurement report • {source}</title>
<style>
body{{font:14px/1.5 'Segoe UI',sans-serif;color:#183348;margin:30px auto;max-width:960px;padding:0 22px}}
h1{{margin:0;font-size:28px}}header{{border-top:5px solid #007e76;padding-top:12px}}
b{{color:#006e66}}section{{display:flex;gap:2%}}figure{{width:49%;margin:0}}
img{{width:100%;height:240px;object-fit:contain;background:#edf3f6}}.plot{{height:185px}}
table{{width:100%;border-collapse:collapse;margin:16px 0}}
td,th{{text-align:right;padding:6px;border-bottom:1px solid #cbd9de}}
tr,figure{{break-inside:avoid}}small{{color:#466479}}@page{{margin:14mm}}
</style><header><b>MEASUREMENT LAB &nbsp; / &nbsp; {datetime.now():%Y-%m-%d %H:%M}</b>
<h1>{source}</h1></header>
<p>{metadata['kind']} • {metadata['mode']} • {quality} • Lens correction {'on' if metadata['lens'] else 'off'}</p>
<section><figure>Original<img src="{uri(cv.imencode('.png',raw)[1])}"></figure>
<figure>Processed<img src="{uri((folder/'overlay.png').read_bytes())}"></figure></section>
<p><b>{metadata['accepted']} accepted</b> • {metadata['rejected']} rejected •
Processing p95 {metadata['p95_ms']:.1f} ms over {metadata['frames']} observations</p>
<table><thead><tr><th>ID</th><th>Long mm</th><th>Short mm</th><th>Area mm²</th>
<th>Eq. Ø mm</th><th>Circularity</th><th>Aspect</th></tr></thead><tbody>{rows}</tbody></table>
{graph}<p><small>Estimated planar dimensions at 0.25 mm/px. Inspect outlines and verify print scale
against an independent reference. Marker residual measures image alignment only.
Equivalent diameter uses silhouette area. Live side lengths use temporal smoothing.</small></p></html>"""
    (folder/"report.html").write_text(html,encoding="utf-8")
