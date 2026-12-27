#!/usr/bin/env python3
"""v0.2.0 showcase: refinement zones, hard constraints, and projection scaling.

Builds a Sunda Strait / Banten fixture mesh with a refined port polygon, a
refined channel corridor, and a tagged breakwater hard-constraint polyline,
then runs a wide-domain stereographic scale-factor accuracy check on a
25-degree by 14-degree Java Sea / Indonesia-scale domain.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from oceanmesh_rs import EdgeFx, GeoData, MeshGen, RefinementZone
from oceanmesh_rs.plotting import plot_mesh
from pyproj import Geod

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures"
SUNDA_BBOX = (105.05, -6.95, 106.65, -5.70)
WIDE_BBOX = (95.0, -12.0, 120.0, 2.0)


def _geodesic_region_means(mesh: Any, geodata: GeoData, h0: float) -> tuple[float, float, float]:
    geod = Geod(ellps="WGS84")
    ll = mesh.to_lonlat()
    elems = mesh.elements.astype(np.int64)
    edges = np.vstack([elems[:, [0, 1]], elems[:, [1, 2]], elems[:, [2, 0]]])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    a, b = edges[:, 0], edges[:, 1]
    _, _, dist = geod.inv(ll.x[a], ll.y[a], ll.x[b], ll.y[b])
    mx = 0.5 * (mesh.x[a] + mesh.x[b])
    my = 0.5 * (mesh.y[a] + mesh.y[b])
    boundary = {tuple(sorted((int(u), int(v)))) for u, v in mesh.boundary_edges}
    interior = np.array([tuple(int(v) for v in e) not in boundary for e in edges])
    bb = geodata.bounds
    db = np.minimum.reduce([mx - bb[0], bb[2] - mx, my - bb[1], bb[3] - my])
    cx, cy = 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])
    corners = [(bb[0], bb[1]), (bb[0], bb[3]), (bb[2], bb[1]), (bb[2], bb[3])]
    near_corner = np.minimum.reduce([np.hypot(mx - ac, my - bc) for ac, bc in corners])
    center_sel = interior & (db > 2.0 * h0) & (np.hypot(mx - cx, my - cy) < 6.0 * h0)
    corner_sel = interior & (db > 2.0 * h0) & (near_corner < 8.0 * h0)
    center_mean = float(dist[center_sel].mean())
    corner_mean = float(dist[corner_sel].mean())
    return center_mean, corner_mean, center_mean / corner_mean


def _wide_scale_check() -> tuple[dict[str, float], GeoData, Any]:
    wide = GeoData.from_files(WIDE_BBOX)
    bb = wide.bounds
    center = np.array([0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])])
    corner = np.array([bb[0], bb[3]])
    k_center = float(wide.projection_scale_factor(center))
    k_corner = float(wide.projection_scale_factor(corner))
    h0 = 40_000.0
    edgefx = EdgeFx(wide, h0=h0, max_el=h0, grade=0.2, grid_spacing=h0)
    mesh = MeshGen(wide, edgefx, max_iter=10, seed=3, max_points=200_000).generate()
    center_mean, corner_mean, ratio = _geodesic_region_means(mesh, wide, h0)
    result = {
        "k_center": k_center,
        "k_corner": k_corner,
        "h0_m": h0,
        "center_mean_edge_m": center_mean,
        "corner_mean_edge_m": corner_mean,
        "center_to_corner_ratio": ratio,
        "center_mean_over_h0": center_mean / h0,
        "corner_mean_over_h0": corner_mean / h0,
    }
    assert abs(k_center - 1.0) < 1e-3
    assert k_corner > 1.01
    assert abs(center_mean / h0 - 1.0) < 0.05
    assert abs(corner_mean / h0 - 1.0) < 0.05
    assert abs(ratio - 1.0) < 0.02
    return result, wide, mesh


def make_figure(
    mesh: Any,
    edgefx: EdgeFx,
    geodata: GeoData,
    port_polygon: np.ndarray,
    channel_line: np.ndarray,
    breakwater: np.ndarray,
    zoom_center: np.ndarray,
    wide: GeoData,
    wide_metrics: dict[str, float],
    figure_path: Path,
) -> None:
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(18, 6.3), constrained_layout=True)
    grid = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.0, 1.25])
    ax_full = fig.add_subplot(grid[0, 0])
    ax_zoom = fig.add_subplot(grid[0, 1])
    ax_wide = fig.add_subplot(grid[0, 2])

    scale = 1000.0 if max(np.ptp(mesh.x), np.ptp(mesh.y)) > 5000.0 else 1.0
    q = mesh.quality()
    plot_mesh(
        mesh,
        ax=ax_full,
        color_by="z",
        show_boundaries=True,
        linewidth=0.08,
        title=f"(a) Sunda/Banten fixture mesh ({mesh.n_elements:,} elements)",
    )
    zoom_box = 10_000.0
    ax_full.add_patch(
        Rectangle(
            ((zoom_center[0] - zoom_box) / scale, (zoom_center[1] - zoom_box) / scale),
            2.0 * zoom_box / scale,
            2.0 * zoom_box / scale,
            fill=False,
            edgecolor="#FFD400",
            lw=1.8,
            ls="--",
        )
    )
    ax_full.text(
        (zoom_center[0] + zoom_box) / scale,
        (zoom_center[1] + zoom_box) / scale,
        " zoom (b)",
        color="#B8860B",
        fontsize=9,
        va="bottom",
        ha="left",
        fontweight="bold",
    )

    plot_mesh(
        mesh,
        ax=ax_zoom,
        color_by="z",
        show_boundaries=False,
        linewidth=0.45,
        colorbar=False,
        title="(b) Port/channel refinement + breakwater constraint",
    )
    zoom_half = 8000.0
    ax_zoom.set_xlim((zoom_center[0] - zoom_half) / scale, (zoom_center[0] + zoom_half) / scale)
    ax_zoom.set_ylim((zoom_center[1] - zoom_half) / scale, (zoom_center[1] + zoom_half) / scale)
    port_closed = np.vstack([port_polygon, port_polygon[:1]]) / scale
    ax_zoom.plot(
        port_closed[:, 0],
        port_closed[:, 1],
        color="#FFD400",
        lw=1.7,
        ls="--",
        label="port polygon (350 m, buffer 1500 m)",
    )
    channel = channel_line / scale
    ax_zoom.plot(
        channel[:, 0],
        channel[:, 1],
        color="#00E5FF",
        lw=1.8,
        ls="-.",
        label="channel corridor (200 m, buffer 800 m)",
    )
    line = breakwater / scale
    ax_zoom.plot(
        line[:, 0],
        line[:, 1],
        color="#FF3B30",
        lw=2.8,
        label="breakwater constraint (tagged)",
        zorder=6,
    )
    for group in mesh.constraint_groups:
        nodes = mesh.nodes[group.nodes]
        ax_zoom.scatter(
            nodes[:, 0] / scale,
            nodes[:, 1] / scale,
            s=26,
            color="#FF3B30",
            edgecolors="white",
            linewidths=0.6,
            zorder=7,
        )
    handles, labels = ax_zoom.get_legend_handles_labels()
    unique = dict(zip(labels, handles, strict=False))
    ax_zoom.legend(unique.values(), unique.keys(), loc="lower right", fontsize=7.5, framealpha=0.9)
    ax_zoom.text(
        0.01,
        0.99,
        f"min angle {q['min_angle_deg']:.1f}°\n"
        f"median {q['median_min_angle_deg']:.1f}°\n"
        f"constraints intact: {len(mesh.constraint_edges)} edges",
        transform=ax_zoom.transAxes,
        va="top",
        ha="left",
        fontsize=8.5,
        bbox={"facecolor": "white", "alpha": 0.82, "edgecolor": "none"},
    )

    lon_grid = np.linspace(95.0, 120.0, 81)
    lat_grid = np.linspace(-12.0, 2.0, 41)
    xx, yy = np.meshgrid(lon_grid, lat_grid)
    metric = wide.to_metric(np.column_stack([xx.ravel(), yy.ravel()]))
    k_values = wide.projection_scale_factor(metric).reshape(xx.shape)
    contour = ax_wide.pcolormesh(
        xx, yy, k_values, shading="auto", cmap="viridis", vmin=1.0, vmax=k_values.max()
    )
    cb = fig.colorbar(contour, ax=ax_wide)
    cb.set_label("projection scale factor k")
    center_lon, center_lat = (
        0.5 * (WIDE_BBOX[0] + WIDE_BBOX[2]),
        0.5 * (WIDE_BBOX[1] + WIDE_BBOX[3]),
    )
    ax_wide.plot(center_lon, center_lat, "o", color="white", mec="black", ms=6)
    ax_wide.plot(WIDE_BBOX[0], WIDE_BBOX[3], "s", color="#FFD400", mec="black", ms=7)
    ax_wide.annotate(
        f"center k={wide_metrics['k_center']:.4f}",
        (center_lon, center_lat),
        xytext=(10, 8),
        textcoords="offset points",
        fontsize=8,
        color="white",
        bbox={"facecolor": "black", "alpha": 0.55, "edgecolor": "none"},
    )
    ax_wide.annotate(
        f"corner k={wide_metrics['k_corner']:.4f}",
        (WIDE_BBOX[0], WIDE_BBOX[3]),
        xytext=(10, -18),
        textcoords="offset points",
        fontsize=8,
        color="black",
        bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
    )
    ax_wide.text(
        0.02,
        0.03,
        f"wide mesh geodesic edges (h0=40 km):\n"
        f"center mean/h0 = {wide_metrics['center_mean_over_h0']:.3f}\n"
        f"corner mean/h0 = {wide_metrics['corner_mean_over_h0']:.3f}\n"
        f"ratio = {wide_metrics['center_to_corner_ratio']:.3f}",
        transform=ax_wide.transAxes,
        fontsize=8,
        va="bottom",
        ha="left",
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
    )
    ax_wide.set_xlabel("longitude (deg)")
    ax_wide.set_ylabel("latitude (deg)")
    ax_wide.set_title("(c) Wide-domain stereographic scale factor k(x, y)")
    fig.savefig(figure_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "examples" / "output" / "refinement_showcase"),
    )
    parser.add_argument(
        "--figure",
        default=str(REPO_ROOT / "docs" / "images" / "refinement_constraints_scale_showcase.png"),
    )
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    land = FIXTURE_DIR / "sunda_banten_land.geojson"
    bathy = FIXTURE_DIR / "sunda_banten_bathy.tif"
    if not land.exists() or not bathy.exists():
        raise SystemExit(f"missing fixtures in {FIXTURE_DIR}")

    t0 = time.perf_counter()
    geodata = GeoData.from_files(SUNDA_BBOX, land, bathy)
    zoom_center = geodata.to_metric(np.array([105.75, -6.05]))
    port_polygon = zoom_center + np.array(
        [[-3000, -2500], [3000, -2500], [3000, 2500], [-3000, 2500]], dtype=float
    )
    channel_line = zoom_center + np.array([[-500, 3000], [-500, 7500]], dtype=float)
    breakwater = zoom_center + np.array([[-2000, 0], [2000, 0]], dtype=float)
    breakwater_lonlat = geodata.to_lonlat(breakwater)
    geodata = GeoData.from_files(
        SUNDA_BBOX,
        land,
        bathy,
        constraints=[{"geometry": breakwater_lonlat, "tag": "Merak breakwater"}],
    )
    edgefx = EdgeFx(
        geodata,
        h0=2000.0,
        max_el=6000.0,
        dis=0.12,
        wl=60.0,
        grade=0.2,
        grid_spacing=300.0,
        refinements=[
            RefinementZone(port_polygon, 350.0, 1500.0, kind="polygon", tag="port"),
            RefinementZone(channel_line, 200.0, 800.0, kind="polyline", tag="channel"),
        ],
    )
    t_setup = time.perf_counter() - t0

    t1 = time.perf_counter()
    mesh = MeshGen(
        geodata,
        edgefx,
        max_iter=12,
        seed=42,
        max_points=1_500_000,
        title="Sunda/Banten refinement + breakwater showcase",
    ).generate()
    t_mesh = time.perf_counter() - t1
    validation = mesh.validate()
    quality = mesh.quality()
    if not validation.valid:
        raise SystemExit(f"mesh validation failed: {validation.errors}")
    if not mesh.constraint_groups:
        raise SystemExit("breakwater constraint group missing from mesh")
    elem_edges = {
        (min(int(a), int(b)), max(int(a), int(b)))
        for tri in mesh.elements.astype(int)
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0]))
    }
    for edge in mesh.constraint_edges:
        assert tuple(int(v) for v in edge) in elem_edges

    wide_metrics, wide, _ = _wide_scale_check()

    figure_path = Path(args.figure)
    if not args.no_plots:
        make_figure(
            mesh,
            edgefx,
            geodata,
            port_polygon,
            channel_line,
            breakwater,
            zoom_center,
            wide,
            wide_metrics,
            figure_path,
        )

    summary = {
        "title": mesh.title,
        "mesh": {
            "n_nodes": mesh.n_nodes,
            "n_elements": mesh.n_elements,
            "min_angle_deg": quality["min_angle_deg"],
            "median_min_angle_deg": quality["median_min_angle_deg"],
            "mean_quality": quality["mean_quality"],
            "valid": validation.valid,
            "constraint_groups": [
                {"tag": g.tag, "n_nodes": int(len(g.nodes)), "closed": g.closed}
                for g in mesh.constraint_groups
            ],
            "constraint_edges": int(len(mesh.constraint_edges)),
        },
        "edgefx": {
            "h0": edgefx.h0,
            "size_min_m": float(edgefx.values.min()),
            "size_max_m": float(edgefx.values.max()),
            "component_names": edgefx.component_names,
            "max_grid_gradient": float(
                max(
                    (np.abs(np.diff(edgefx.values, axis=1)) / np.diff(edgefx.x)[None, :]).max(),
                    (np.abs(np.diff(edgefx.values, axis=0)) / np.diff(edgefx.y)[:, None]).max(),
                )
            ),
        },
        "wide_domain_scale_check": wide_metrics,
        "timings_s": {"setup": t_setup, "meshgen": t_mesh},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"[showcase] {mesh.n_nodes:,} nodes, {mesh.n_elements:,} elements | "
        f"min_angle={quality['min_angle_deg']:.2f} deg, "
        f"median={quality['median_min_angle_deg']:.2f} deg | "
        f"constraints={len(mesh.constraint_edges)} edges intact | valid={validation.valid}"
    )
    print(
        f"[showcase] EdgeFx sizes {edgefx.stats()['min']:.0f}-{edgefx.stats()['max']:.0f} m, "
        f"max grid gradient {summary['edgefx']['max_grid_gradient']:.3f}"
    )
    print(
        "[showcase] wide-domain scale check: "
        f"k_center={wide_metrics['k_center']:.4f}, k_corner={wide_metrics['k_corner']:.4f}, "
        f"center/h0={wide_metrics['center_mean_over_h0']:.3f}, "
        f"corner/h0={wide_metrics['corner_mean_over_h0']:.3f}, "
        f"ratio={wide_metrics['center_to_corner_ratio']:.3f}"
    )
    if not args.no_plots:
        print(f"[showcase] figure written to {figure_path}")
    print(f"[showcase] summary written to {out_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
