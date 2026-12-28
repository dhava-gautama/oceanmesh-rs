"""Self-contained HTML diagnostic explorer for :class:`oceanmesh_rs.Mesh`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def _element_metrics(mesh: Any) -> dict[str, np.ndarray]:
    pts = np.asarray(mesh.nodes, dtype=np.float64)
    elems = np.asarray(mesh.elements, dtype=np.int64)
    tri = pts[elems]
    a = tri[:, 0]
    b = tri[:, 1]
    c = tri[:, 2]
    ab = b - a
    bc = c - b
    ca = a - c
    angles = []
    for u, v in ((ab, -ca), (-ab, bc), (-bc, ca)):
        nu = np.maximum(np.linalg.norm(u, axis=1), 1e-30)
        nv = np.maximum(np.linalg.norm(v, axis=1), 1e-30)
        cosang = np.clip(np.sum(u * v, axis=1) / (nu * nv), -1.0, 1.0)
        angles.append(np.degrees(np.arccos(cosang)))
    a0, a1, a2 = angles
    min_angle = np.minimum(np.minimum(a0, a1), a2)
    max_angle = np.maximum(np.maximum(a0, a1), a2)

    z = np.asarray(mesh.z, dtype=np.float64)
    depth = np.maximum(-z, 0.0)
    edge_pairs = ((0, 1), (1, 2), (2, 0))
    rx0 = np.zeros(len(elems), dtype=np.float64)
    h_min = np.full(len(elems), np.inf, dtype=np.float64)
    for i, j in edge_pairs:
        ni = elems[:, i]
        nj = elems[:, j]
        di = depth[ni]
        dj = depth[nj]
        wet = (di > 0.0) & (dj > 0.0)
        ratio = np.where(wet, np.abs(di - dj) / np.maximum(di + dj, 1e-30), 0.0)
        rx0 = np.maximum(rx0, ratio)
        length = np.linalg.norm(pts[nj] - pts[ni], axis=1)
        h_min = np.minimum(h_min, length)
    tri_depth = np.maximum(-z[elems], 1.0)
    speed = np.mean(np.sqrt(9.807 * tri_depth) + np.sqrt(9.807 / tri_depth), axis=1)
    cfl_dt = h_min / speed
    cfl_dt = np.where(np.isfinite(cfl_dt), cfl_dt, 0.0)
    return {
        "min_angle_deg": min_angle,
        "max_angle_deg": max_angle,
        "rx0": rx0,
        "cfl_dt": cfl_dt,
    }


_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>__TITLE__</title>
<style>
  :root { color-scheme: dark; }
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, sans-serif;
         background: #0d1117; color: #e6edf3; }
  header { padding: 10px 16px; background: #161b22; border-bottom: 1px solid #30363d;
           display: flex; flex-wrap: wrap; gap: 14px; align-items: center; }
  header h1 { font-size: 15px; margin: 0; font-weight: 600; }
  label { font-size: 13px; display: inline-flex; align-items: center; gap: 6px; }
  select { background: #0d1117; color: #e6edf3; border: 1px solid #30363d;
           border-radius: 4px; padding: 3px 6px; }
  main { display: flex; flex-direction: column; height: calc(100vh - 50px); }
  #wrap { position: relative; flex: 1; min-height: 300px; }
  canvas { display: block; width: 100%; height: 100%; cursor: crosshair; }
  #info { position: absolute; left: 12px; bottom: 12px; background: rgba(22,27,34,.92);
          border: 1px solid #30363d; border-radius: 6px; padding: 8px 10px;
          font-size: 12px; line-height: 1.45; white-space: pre; pointer-events: none; }
  #tip { position: absolute; display: none; background: rgba(22,27,34,.96);
         border: 1px solid #30363d; border-radius: 4px; padding: 5px 7px;
         font-size: 11px; pointer-events: none; white-space: pre; }
  #legend { display: flex; align-items: center; gap: 8px; font-size: 12px; }
  #legend canvas { width: 140px; height: 12px; border-radius: 2px; }
</style>
</head>
<body>
<header>
  <h1>__TITLE__</h1>
  <label>Color:
    <select id="metric">
      <option value="min_angle_deg">min_angle_deg</option>
      <option value="max_angle_deg">max_angle_deg</option>
      <option value="rx0">rx0</option>
      <option value="cfl_dt">cfl_dt</option>
    </select>
  </label>
  <label><input type="checkbox" id="showEdges" checked> Mesh edges</label>
  <label><input type="checkbox" id="showConstraints" checked> Constraint edges</label>
  <div id="legend"><span id="lo"></span>
    <canvas id="ramp" width="140" height="12"></canvas><span id="hi"></span></div>
</header>
<main>
  <div id="wrap">
    <canvas id="view"></canvas>
    <div id="info"></div>
    <div id="tip"></div>
  </div>
</main>
<script>
const DATA = __DATA__;
const NODES = DATA.nodes;
const ELEMS = DATA.elements;
const METRICS = DATA.metrics;
const CONSTRAINTS = DATA.constraint_edges;
const BOUNDARY = DATA.boundary_edges;
const ctx = document.getElementById('view').getContext('2d');
const wrap = document.getElementById('wrap');
const tip = document.getElementById('tip');
let transform = {scale: 1, ox: 0, oy: 0};

function computeTransform() {
  const w = wrap.clientWidth, h = wrap.clientHeight;
  let minx = Infinity, maxx = -Infinity, miny = Infinity, maxy = -Infinity;
  for (const p of NODES) {
    if (p[0] < minx) minx = p[0];
    if (p[0] > maxx) maxx = p[0];
    if (p[1] < miny) miny = p[1];
    if (p[1] > maxy) maxy = p[1];
  }
  const pad = 36;
  const dx = Math.max(maxx - minx, 1e-12), dy = Math.max(maxy - miny, 1e-12);
  const scale = Math.min((w - 2 * pad) / dx, (h - 2 * pad) / dy);
  const ox = (w - scale * (minx + maxx)) / 2;
  const oy = (h + scale * (miny + maxy)) / 2;
  transform = {scale, ox, oy};
}

function toPx(p) {
  return [transform.ox + transform.scale * p[0], transform.oy - transform.scale * p[1]];
}

function colormap(t) {
  t = Math.max(0, Math.min(1, t));
  const stops = [[68,1,84],[59,82,139],[33,145,140],[94,201,98],[253,231,37]];
  const x = t * (stops.length - 1);
  const i = Math.min(Math.floor(x), stops.length - 2);
  const f = x - i;
  const a = stops[i], b = stops[i + 1];
  return [a[0]+(b[0]-a[0])*f, a[1]+(b[1]-a[1])*f, a[2]+(b[2]-a[2])*f];
}

function drawRamp(lo, hi) {
  const rc = document.getElementById('ramp').getContext('2d');
  for (let x = 0; x < 140; x++) {
    const [r,g,b] = colormap(x / 139);
    rc.fillStyle = `rgb(${r|0},${g|0},${b|0})`;
    rc.fillRect(x, 0, 1, 12);
  }
  document.getElementById('lo').textContent = lo.toPrecision(4);
  document.getElementById('hi').textContent = hi.toPrecision(4);
}

let metricRange = {lo: 0, hi: 1};

function draw() {
  computeTransform();
  const dpr = window.devicePixelRatio || 1;
  const w = wrap.clientWidth, h = wrap.clientHeight;
  ctx.canvas.width = w * dpr; ctx.canvas.height = h * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const metric = document.getElementById('metric').value;
  const values = METRICS[metric];
  const sorted = values.slice().sort((a,b) => a-b);
  const lo = sorted[Math.floor(0.01 * (sorted.length - 1))] ?? 0;
  const hi = sorted[Math.floor(0.99 * (sorted.length - 1))] ?? 1;
  metricRange = {lo, hi};
  drawRamp(lo, hi);
  const span = Math.max(hi - lo, 1e-12);
  for (let e = 0; e < ELEMS.length; e++) {
    const tri = ELEMS[e];
    const p0 = toPx(NODES[tri[0]]), p1 = toPx(NODES[tri[1]]), p2 = toPx(NODES[tri[2]]);
    const [r,g,b] = colormap((values[e] - lo) / span);
    ctx.fillStyle = `rgb(${r|0},${g|0},${b|0})`;
    ctx.beginPath();
    ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]);
    ctx.closePath(); ctx.fill();
    if (document.getElementById('showEdges').checked) {
      ctx.strokeStyle = 'rgba(0,0,0,0.18)';
      ctx.lineWidth = 0.35;
      ctx.stroke();
    }
  }
  if (document.getElementById('showConstraints').checked) {
    ctx.strokeStyle = '#ff5c5c';
    ctx.lineWidth = 2.0;
    for (const [a, b] of CONSTRAINTS) {
      const pa = toPx(NODES[a]), pb = toPx(NODES[b]);
      ctx.beginPath(); ctx.moveTo(pa[0], pa[1]); ctx.lineTo(pb[0], pb[1]); ctx.stroke();
    }
  }
}

function pointInTri(px, py, a, b, c) {
  const d1 = (px - b[0]) * (a[1] - b[1]) - (a[0] - b[0]) * (py - b[1]);
  const d2 = (px - c[0]) * (b[1] - c[1]) - (b[0] - c[0]) * (py - c[1]);
  const d3 = (px - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (py - a[1]);
  const neg = (d1 < 0) || (d2 < 0) || (d3 < 0);
  const pos = (d1 > 0) || (d2 > 0) || (d3 > 0);
  return !(neg && pos);
}

ctx.canvas.addEventListener('mousemove', (ev) => {
  const rect = ctx.canvas.getBoundingClientRect();
  const mx = ev.clientX - rect.left, my = ev.clientY - rect.top;
  for (let e = 0; e < ELEMS.length; e++) {
    const tri = ELEMS[e];
    const a = toPx(NODES[tri[0]]), b = toPx(NODES[tri[1]]), c = toPx(NODES[tri[2]]);
    if (pointInTri(mx, my, a, b, c)) {
      tip.style.display = 'block';
      tip.style.left = (ev.clientX + 12) + 'px';
      tip.style.top = (ev.clientY + 12) + 'px';
      tip.textContent = `element ${e}\\n` + Object.keys(METRICS).map(
        (k) => `${k}: ${METRICS[k][e].toPrecision(4)}`
      ).join('\\n');
      return;
    }
  }
  tip.style.display = 'none';
});
ctx.canvas.addEventListener('mouseleave', () => { tip.style.display = 'none'; });
document.getElementById('metric').addEventListener('change', draw);
document.getElementById('showEdges').addEventListener('change', draw);
document.getElementById('showConstraints').addEventListener('change', draw);
window.addEventListener('resize', draw);
document.getElementById('info').textContent = DATA.info;
draw();
</script>
</body>
</html>
"""


def mesh_to_html(
    mesh: Any,
    *,
    output_html: str | Path | None = None,
    title: str | None = None,
    max_elements: int | None = None,
) -> str:
    """Return a self-contained HTML diagnostic viewer for ``mesh``.

    Elements are colored by ``min_angle_deg``, ``max_angle_deg``, ``rx0`` or
    ``cfl_dt``; PSLG constraint edges are overlaid. When ``output_html`` is
    provided, the HTML is also written to that path.
    """
    elems = np.asarray(mesh.elements, dtype=np.int64)
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    if max_elements is not None and len(elems) > int(max_elements):
        elems = elems[: int(max_elements)]
    metrics = _element_metrics(mesh)
    if max_elements is not None and len(elems) < len(metrics["min_angle_deg"]):
        metrics = {k: v[: len(elems)] for k, v in metrics.items()}
    q = mesh.quality()
    constraint_edges = np.asarray(mesh.constraint_edges, dtype=np.int64)
    boundary_edges = np.asarray(mesh.boundary_edges, dtype=np.int64)
    data = {
        "nodes": np.round(nodes, 10).tolist(),
        "elements": elems.tolist(),
        "metrics": {k: np.round(v, 8).tolist() for k, v in metrics.items()},
        "constraint_edges": constraint_edges.tolist(),
        "boundary_edges": boundary_edges.tolist(),
        "info": (
            f"nodes: {mesh.n_nodes}\n"
            f"elements: {mesh.n_elements}\n"
            f"min_angle_deg: {q.get('min_angle_deg', float('nan')):.3f}\n"
            f"max_angle_deg: {q.get('max_angle_deg', float('nan')):.3f}\n"
            f"rx0: {q.get('rx0', float('nan')):.4f}\n"
            f"cfl_dt: {q.get('cfl_dt', float('nan')):.3f} s\n"
            f"crs: {mesh.crs}"
        ),
    }
    page_title = title if title is not None else (mesh.title or "oceanmesh-rs diagnostics")
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    html = _TEMPLATE.replace("__TITLE__", str(page_title).replace("<", "&lt;")).replace(
        "__DATA__", payload
    )
    if output_html is not None:
        path = Path(output_html)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(html, encoding="utf-8")
    return html
