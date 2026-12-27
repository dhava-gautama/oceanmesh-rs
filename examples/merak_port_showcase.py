#!/usr/bin/env python3
"""Merak Port–centered Sunda Strait showcase (nested sizing + constraints).

Builds a regional Sunda Strait forcing box (``h0`` nearshore to ``max_el``
offshore) and nests high-resolution patches from the multi-resolution ``EdgeFx``:

* Merak Port basin and Pulau Merak Besar channel polygon (``h_target`` 30–40 m)
  specified in WGS84 lon/lat and auto-reprojected into the local metric CRS.
* Merak–Bakauheni ferry corridor polyline (``h_target`` 120–150 m), with the rest of
  the corridor specified in WGS84 lon/lat.
* Tagged breakwater hard constraint (PSLG breakline) inside the port basin.
* Named open boundaries (``south_sunda_strait``, ``west_sunda_strait``,
  ``north_java_sea``) preserved through ``fort.14``, ``.gr3``, ``.msh``,
  MIKE 21, and CF/UGRID exports.

Raw DEMNAS/BATNAS tiles are not committed. Point the script at local sources
with ``--demnas-dir`` / ``--batnas-dir`` or the ``DEMNAS_DIR`` / ``BATNAS_DIR``
environment variables.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")

from oceanmesh_rs import EdgeFx, GeoData, MeshGen
from oceanmesh_rs.edgefx import RefinementZone
from oceanmesh_rs.geodata import ConstraintLine, OpenBoundary
from oceanmesh_rs.rasters import normalize_raster_sources

try:
    from .common import assert_separated_island
except ImportError:  # run as a direct script from examples/
    from common import assert_separated_island

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BBOX = (105.55, -6.25, 106.15, -5.75)
DEFAULT_PORT_ZOOM = (105.965, -5.970, 106.025, -5.905)
DEFAULT_CORRIDOR_ZOOM = (105.73, -5.940, 105.90, -5.850)
MERAK_ISLAND_LONLAT = (105.989, -5.9339)
MERAK_CHANNEL_LONLAT = (105.9975, -5.9355)
FINE_WINDOW_MARGIN_DEG = 0.012


def _edge_line(p0: tuple[float, float], p1: tuple[float, float]) -> np.ndarray:
    return np.asarray([p0, p1], dtype=np.float64)


MERAK_PORT_POLYGON = np.array(
    [
        [105.974, -5.950],
        [106.008, -5.950],
        [106.008, -5.920],
        [105.974, -5.920],
    ],
    dtype=np.float64,
)

FERRY_CORRIDOR = np.array(
    [
        [105.998, -5.938],
        [105.955, -5.932],
        [105.905, -5.915],
        [105.855, -5.898],
        [105.805, -5.882],
        [105.758, -5.868],
    ],
    dtype=np.float64,
)

BREAKWATER = np.array(
    [
        [105.983, -5.947],
        [105.991, -5.948],
        [105.999, -5.947],
    ],
    dtype=np.float64,
)


def save_telescoping_figure(
    mesh: Any,
    geodata: GeoData,
    edgefx: EdgeFx,
    figure_path: Path,
    port_zoom: tuple[float, float, float, float],
    corridor_zoom: tuple[float, float, float, float],
    smooth_report: dict[str, Any],
    fv_report: dict[str, Any],
) -> None:
    """Write a four-panel telescoping figure: region, size, port, corridor."""
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Polygon as MplPolygon

    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 12.5), constrained_layout=True)
    ax_region, ax_size, ax_port, ax_corridor = axes.ravel()

    x = mesh.x
    y = mesh.y
    scale = 1000.0
    elements = mesh.elements.astype(np.int32)
    xk = x / scale
    yk = y / scale
    triang = mtri.Triangulation(xk, yk, elements)

    # (a) Regional mesh colored by bed elevation.
    mpl = ax_region.tripcolor(triang, mesh.z, cmap="Blues_r", shading="gouraud")
    cb = fig.colorbar(mpl, ax=ax_region, shrink=0.85, pad=0.02)
    cb.set_label("bed elevation z (m)")
    ax_region.triplot(triang, color="#555555", lw=0.12, alpha=0.25)
    bbox_metric = geodata.to_metric(
        np.asarray(
            [
                [DEFAULT_BBOX[0], DEFAULT_BBOX[1]],
                [DEFAULT_BBOX[2], DEFAULT_BBOX[3]],
            ],
            dtype=np.float64,
        )
    )
    x0, x1 = float(bbox_metric[:, 0].min()), float(bbox_metric[:, 0].max())
    y0, y1 = float(bbox_metric[:, 1].min()), float(bbox_metric[:, 1].max())
    ax_region.set_xlim(x0 / scale, x1 / scale)
    ax_region.set_ylim(y0 / scale, y1 / scale)
    for zone in edgefx.refinements:
        if zone.kind != "polygon":
            continue
        ring = np.asarray(zone.geometry, dtype=np.float64)
        ring_m = geodata.to_metric(ring) if zone.crs is not None else ring
        ax_region.add_patch(
            MplPolygon(
                ring_m / scale,
                closed=True,
                facecolor="none",
                edgecolor="#D62728",
                lw=1.6,
                ls="--",
            )
        )
    for line in geodata.open_boundaries_m:
        pts = line / scale
        ax_region.plot(pts[:, 0], pts[:, 1], color="#0072B2", lw=2.4)
    for index, label in enumerate(geodata.open_boundary_labels):
        if label is None:
            continue
        line = geodata.open_boundaries_m[index]
        mid = line[len(line) // 2] / scale
        ax_region.annotate(
            label,
            (mid[0], mid[1]),
            fontsize=8,
            color="#004C7A",
            fontweight="bold",
            ha="center",
            va="center",
            bbox={"facecolor": "white", "alpha": 0.72, "edgecolor": "none", "pad": 1.5},
        )
    ax_region.set_title(
        f"(a) Regional Sunda Strait mesh — {mesh.n_nodes:,} nodes, {mesh.n_elements:,} elements"
    )
    ax_region.set_xlabel("x (km, local stereographic)")
    ax_region.set_ylabel("y (km)")

    # (b) Local target edge length sampled from the nested size grid.
    node_h = np.asarray(edgefx.sample(mesh.nodes), dtype=np.float64)
    face_h = node_h[mesh.elements].mean(axis=1)
    norm = LogNorm(vmin=float(np.min(face_h)), vmax=float(np.max(face_h)))
    mpl2 = ax_size.tripcolor(triang, facecolors=face_h, cmap="turbo_r", shading="flat", norm=norm)
    cb2 = fig.colorbar(mpl2, ax=ax_size, shrink=0.85, pad=0.02)
    cb2.set_label("sampled local edge length h (m)")
    ax_size.triplot(triang, color="#333333", lw=0.08, alpha=0.18)
    ax_size.set_xlim(x0 / scale, x1 / scale)
    ax_size.set_ylim(y0 / scale, y1 / scale)
    ax_size.set_title("(b) Nested sizing telescope (35 m port → 140 m corridor → km offshore)")
    ax_size.set_xlabel("x (km)")
    ax_size.set_ylabel("y (km)")

    def zoom_panel(
        ax: Any,
        zoom_bbox: tuple[float, float, float, float],
        title: str,
        show_constraint: bool = False,
    ) -> None:
        corners = geodata.to_metric(
            np.asarray(
                [
                    [zoom_bbox[0], zoom_bbox[1]],
                    [zoom_bbox[2], zoom_bbox[3]],
                ],
                dtype=np.float64,
            )
        )
        zx0, zx1 = float(corners[:, 0].min()), float(corners[:, 0].max())
        zy0, zy1 = float(corners[:, 1].min()), float(corners[:, 1].max())
        mplz = ax.tripcolor(triang, mesh.z, cmap="Blues_r", shading="gouraud")
        ax.triplot(triang, color="#303030", lw=0.28, alpha=0.55)
        for ns in mesh.nodestrings:
            if len(ns.nodes) < 2:
                continue
            pts = mesh.nodes[ns.nodes] / scale
            if ns.tag == "open":
                ax.plot(pts[:, 0], pts[:, 1], color="#0072B2", lw=1.8)
            else:
                ax.plot(pts[:, 0], pts[:, 1], color="#111111", lw=0.8)
        if show_constraint:
            for group in mesh.constraint_groups:
                pts = mesh.nodes[group.nodes] / scale
                ax.plot(pts[:, 0], pts[:, 1], color="#D62728", lw=2.0)
        ax.set_xlim(zx0 / scale, zx1 / scale)
        ax.set_ylim(zy0 / scale, zy1 / scale)
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.set_xlabel("x (km)")
        ax.set_ylabel("y (km)")
        return mplz

    mplz = zoom_panel(
        ax_port,
        port_zoom,
        "(c) Merak Port basin, Pulau Merak Besar channel & breakwater constraint",
        show_constraint=True,
    )
    port_ring = geodata.to_metric(MERAK_PORT_POLYGON)
    ax_port.add_patch(
        MplPolygon(
            port_ring / scale,
            closed=True,
            facecolor="none",
            edgecolor="#D62728",
            lw=1.4,
            ls="--",
        )
    )
    cbz = fig.colorbar(mplz, ax=ax_port, shrink=0.85, pad=0.02)
    cbz.set_label("bed elevation z (m)")
    zoom_panel(
        ax_corridor,
        corridor_zoom,
        "(d) Merak–Bakauheni ferry corridor refinement",
    )

    q = mesh.quality()
    annotation = (
        f"min angle {q['min_angle_deg']:.1f}° (median {q['median_min_angle_deg']:.1f}°)\n"
        f"obtuse {q['obtuse_count']} ({q['obtuse_fraction'] * 100:.1f}%)\n"
        f"rx0 ≤ {smooth_report['final_rx0']:.2f}, CFL dt {q['cfl_dt']:.2f} s\n"
        f"FV moves {fv_report['smoothed_moves']}, flips {fv_report['flips']}"
    )
    ax_port.text(
        0.99,
        0.01,
        annotation,
        transform=ax_port.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
    )
    for ax, label in (
        (ax_region, "(a)"),
        (ax_size, "(b)"),
        (ax_port, "(c)"),
        (ax_corridor, "(d)"),
    ):
        ax.text(
            0.01,
            0.99,
            label,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontweight="bold",
            bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
        )
    fig.savefig(figure_path, dpi=165, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--demnas-dir",
        default=os.environ.get("DEMNAS_DIR"),
        help="DEMNAS source: GeoTIFF, tile directory, glob, or VRT (or set DEMNAS_DIR)",
    )
    parser.add_argument(
        "--batnas-dir",
        default=os.environ.get("BATNAS_DIR"),
        help="BATNAS source: GeoTIFF, tile directory, glob, or VRT (or set BATNAS_DIR)",
    )
    parser.add_argument("--bbox", nargs=4, type=float, default=list(DEFAULT_BBOX))
    parser.add_argument("--port-zoom", nargs=4, type=float, default=list(DEFAULT_PORT_ZOOM))
    parser.add_argument("--corridor-zoom", nargs=4, type=float, default=list(DEFAULT_CORRIDOR_ZOOM))
    parser.add_argument("--contour-level", type=float, default=0.0)
    parser.add_argument("--raster-resolution", type=float, default=0.0005)
    parser.add_argument("--fine-raster-resolution", type=float, default=0.0001)
    parser.add_argument("--fine-simplify-tolerance", type=float, default=0.00005)
    parser.add_argument("--max-raster-pixels", type=int, default=4_000_000)
    parser.add_argument("--blend-level", type=float, default=0.0)
    parser.add_argument("--blend-half-width", type=float, default=2.0)
    parser.add_argument("--simplify-tolerance", type=float, default=0.0003)
    parser.add_argument(
        "--h0", type=float, default=900.0, help="regional nearshore edge length (m)"
    )
    parser.add_argument("--max-el", type=float, default=2800.0, help="offshore edge length (m)")
    parser.add_argument("--wl", type=float, default=60.0, help="elements per M2 wavelength")
    parser.add_argument("--dis", type=float, default=0.12, help="shoreline-distance growth rate")
    parser.add_argument("--grade", type=float, default=0.20, help="size-function gradient limit")
    parser.add_argument(
        "--port-h-target", type=float, default=35.0, help="port basin edge length (m)"
    )
    parser.add_argument(
        "--corridor-h-target", type=float, default=140.0, help="ferry corridor edge length (m)"
    )
    parser.add_argument("--port-buffer", type=float, default=500.0)
    parser.add_argument("--corridor-buffer", type=float, default=400.0)
    parser.add_argument("--max-iter", type=int, default=18)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-rx0", type=float, default=0.25)
    parser.add_argument("--smooth-iter", type=int, default=400)
    parser.add_argument("--fv-iterations", type=int, default=6)
    parser.add_argument("--out", default=str(REPO_ROOT / "examples" / "output" / "merak_port"))
    parser.add_argument("--figure", default=None, help="diagnostic PNG path")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    if not args.demnas_dir:
        parser.error("provide --demnas-dir or set DEMNAS_DIR")
    if not args.batnas_dir:
        parser.error("provide --batnas-dir or set BATNAS_DIR")
    try:
        demnas_count = len(normalize_raster_sources(args.demnas_dir))
    except (FileNotFoundError, ValueError) as exc:
        parser.error(f"DEMNAS source not usable: {exc}")
    try:
        batnas_count = len(normalize_raster_sources(args.batnas_dir))
    except (FileNotFoundError, ValueError) as exc:
        parser.error(f"BATNAS source not usable: {exc}")

    bbox = tuple(float(v) for v in args.bbox)
    port_zoom = tuple(float(v) for v in args.port_zoom)
    corridor_zoom = tuple(float(v) for v in args.corridor_zoom)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build WGS84 open boundaries along the requested regional bbox edges.
    open_boundaries = [
        OpenBoundary(
            _edge_line((bbox[0], bbox[1]), (bbox[2], bbox[1])),
            label="south_sunda_strait",
        ),
        OpenBoundary(
            _edge_line((bbox[0], bbox[1]), (bbox[0], bbox[3])),
            label="west_sunda_strait",
        ),
        OpenBoundary(
            _edge_line((bbox[0], bbox[3]), (bbox[2], bbox[3])),
            label="north_java_sea",
        ),
        OpenBoundary(
            _edge_line((bbox[2], bbox[1]), (bbox[2], bbox[3])),
            label="east_banten_bay",
        ),
    ]
    constraints = [ConstraintLine(points=BREAKWATER, tag="merak_breakwater")]

    fine_bbox = (
        max(bbox[0], float(MERAK_PORT_POLYGON[:, 0].min()) - FINE_WINDOW_MARGIN_DEG),
        max(bbox[1], float(MERAK_PORT_POLYGON[:, 1].min()) - FINE_WINDOW_MARGIN_DEG),
        min(bbox[2], float(MERAK_PORT_POLYGON[:, 0].max()) + FINE_WINDOW_MARGIN_DEG),
        min(bbox[3], float(MERAK_PORT_POLYGON[:, 1].max()) + FINE_WINDOW_MARGIN_DEG),
    )
    raster_window_specs: list[dict[str, Any]] = []
    if (
        args.fine_raster_resolution > 0.0
        and fine_bbox[2] > fine_bbox[0]
        and fine_bbox[3] > fine_bbox[1]
    ):
        raster_window_specs.append(
            {
                "bbox": fine_bbox,
                "resolution": args.fine_raster_resolution,
                "simplify_tolerance": args.fine_simplify_tolerance,
            }
        )

    t0 = time.perf_counter()
    geodata = GeoData.from_files(
        bbox,
        topo_path=args.demnas_dir,
        bathy_path=args.batnas_dir,
        contour_level=args.contour_level,
        raster_resolution=args.raster_resolution,
        raster_windows=raster_window_specs or None,
        max_raster_pixels=args.max_raster_pixels,
        blend_level=args.blend_level,
        blend_half_width=args.blend_half_width,
        simplify_tolerance=args.simplify_tolerance,
        open_boundaries=open_boundaries,
        constraints=constraints,
        pinch_buffer=1e-7,
    )
    t_geodata = time.perf_counter() - t0

    refinements = [
        RefinementZone(
            geometry=MERAK_PORT_POLYGON,
            h_target=args.port_h_target,
            buffer=args.port_buffer,
            kind="polygon",
            tag="merak_port_pulau_merak_besar",
            crs="EPSG:4326",
        ),
        RefinementZone(
            geometry=FERRY_CORRIDOR,
            h_target=args.corridor_h_target,
            buffer=args.corridor_buffer,
            kind="polyline",
            tag="merak_bakauheni_ferry_corridor",
            crs="EPSG:4326",
        ),
    ]

    t1 = time.perf_counter()
    edgefx = EdgeFx(
        geodata,
        h0=args.h0,
        max_el=args.max_el,
        wl=args.wl,
        dis=args.dis,
        grade=args.grade,
        refinements=refinements,
        nested=True,
    )
    t_edgefx = time.perf_counter() - t1

    t2 = time.perf_counter()
    mesh = MeshGen(
        geodata,
        edgefx,
        max_iter=args.max_iter,
        seed=args.seed,
        title="Merak Port nested Sunda Strait topobathy mesh",
    ).generate()
    t_mesh = time.perf_counter() - t2

    t3 = time.perf_counter()
    fv_report = mesh.optimize_fv(max_iter=args.fv_iterations)
    mesh.sample_bathymetry(geodata)
    smooth_report = mesh.smooth_bathymetry(max_rx0=args.max_rx0, max_iter=args.smooth_iter)
    t_post = time.perf_counter() - t3

    quality = mesh.quality()
    validation = mesh.validate()
    if not validation.valid:
        raise SystemExit("generated mesh failed topology validation")
    if float(mesh.z.max()) > 1e-9:
        raise SystemExit(f"wet mesh carries positive bed elevation: {mesh.z.max():.3f} m")
    if quality["min_angle_deg"] < 20.0 - 1e-6:
        raise SystemExit(f"min_angle {quality['min_angle_deg']:.2f} deg is below 20 deg")
    if quality["rx0"] > args.max_rx0 + 1e-6:
        raise SystemExit(f"rx0 {quality['rx0']:.4f} exceeds max_rx0={args.max_rx0}")
    island_check = assert_separated_island(mesh, geodata, MERAK_ISLAND_LONLAT, MERAK_CHANNEL_LONLAT)

    t4 = time.perf_counter()
    lonlat = mesh.to_lonlat()
    outputs = {
        "fort14": "merak_port.fort.14",
        "gr3": "merak_port.gr3",
        "ugrid": "merak_port_ugrid.nc",
        "fvcom_prefix": "merak_port_fvcom",
        "mike21": "merak_port.mesh",
        "sms_2dm": "merak_port.2dm",
        "gmsh": "merak_port.msh",
        "triangle_prefix": "merak_port_swan",
        "ww3_obc": "merak_port.obc",
        "swan_boundary": "merak_port_open.swan",
        "explore_html": "merak_port_explore.html",
    }
    lonlat.write_fort14(out_dir / outputs["fort14"])
    lonlat.write_gr3(out_dir / outputs["gr3"])
    lonlat.write_ugrid(out_dir / outputs["ugrid"])
    lonlat.write_fvcom(out_dir / outputs["fvcom_prefix"])
    lonlat.write_mike21(out_dir / outputs["mike21"])
    lonlat.write_2dm(out_dir / outputs["sms_2dm"])
    lonlat.write_msh(out_dir / outputs["gmsh"])
    mesh.write_triangle(out_dir / outputs["triangle_prefix"])
    mesh.write_ww3_obc(out_dir / outputs["ww3_obc"])
    mesh.write_swan_boundary(out_dir / outputs["swan_boundary"])
    mesh.explore(out_dir / outputs["explore_html"])
    t_write = time.perf_counter() - t4

    figure_path = Path(args.figure) if args.figure else out_dir / "merak_port_nested_mesh.png"
    if not args.no_plots:
        save_telescoping_figure(
            mesh,
            geodata,
            edgefx,
            figure_path,
            port_zoom,
            corridor_zoom,
            smooth_report,
            fv_report,
        )

    summary = {
        "title": mesh.title,
        "bbox_lonlat": list(bbox),
        "port_zoom_lonlat": list(port_zoom),
        "corridor_zoom_lonlat": list(corridor_zoom),
        "sources": {
            "demnas_tiles": demnas_count,
            "batnas_sources": batnas_count,
            "raster_resolution_deg": geodata.raster_resolution_deg,
            "raster_windows": geodata.raster_windows,
            "contour_level_m": args.contour_level,
        },
        "parameters": {
            "h0_m": args.h0,
            "max_el_m": args.max_el,
            "wl_elements_per_wavelength": args.wl,
            "dis": args.dis,
            "grade": args.grade,
            "port_h_target_m": args.port_h_target,
            "port_buffer_m": args.port_buffer,
            "corridor_h_target_m": args.corridor_h_target,
            "corridor_buffer_m": args.corridor_buffer,
            "max_iter": args.max_iter,
            "seed": args.seed,
            "max_rx0": args.max_rx0,
            "smooth_iter": args.smooth_iter,
            "fv_iterations": args.fv_iterations,
            "fine_raster_resolution_deg": args.fine_raster_resolution,
        },
        "nested": {
            "enabled": bool(edgefx.is_nested),
            "n_patches": len(edgefx.nested_patches),
            "patches": [
                {
                    "bbox": list(patch["bbox"]),
                    "spacing_m": float(patch["spacing"]),
                    "kind": patch["kind"],
                    "tag": patch["tag"],
                    "n_refinements": int(patch["n_refinements"]),
                }
                for patch in edgefx.nested_patches
            ],
            "edgefx_params": edgefx.params,
        },
        "named_open_boundaries": [
            {"label": label, "n_nodes": len(line)}
            for label, line in zip(
                geodata.open_boundary_labels, geodata.open_boundaries_m, strict=True
            )
        ],
        "breakwater_constraint": {
            "tag": "merak_breakwater",
            "n_groups": len(mesh.constraint_groups),
            "group_nodes": [len(group.nodes) for group in mesh.constraint_groups],
        },
        "timings_s": {
            "geodata": t_geodata,
            "edgefx": t_edgefx,
            "meshgen": t_mesh,
            "fv_and_bathymetry": t_post,
            "write_io": t_write,
            "total": t_geodata + t_edgefx + t_mesh + t_post + t_write,
        },
        "mesh": {
            "n_nodes": mesh.n_nodes,
            "n_elements": mesh.n_elements,
            "n_open_nodestrings": len(mesh.open_nodestrings),
            "n_land_nodestrings": len(mesh.land_nodestrings),
            "open_boundary_labels": sorted(
                {ns.label for ns in mesh.open_nodestrings if ns.label is not None}
            ),
            "total_area_m2": mesh.total_area(),
            "z_min_m": float(mesh.z.min()),
            "z_max_m": float(mesh.z.max()),
            "size_min_m": float(edgefx.stats()["min"]),
            "size_max_m": float(edgefx.stats()["max"]),
        },
        "quality": quality,
        "bathymetry_smoothing": smooth_report,
        "fv_optimize": fv_report,
        "validation": {
            "valid": validation.valid,
            "errors": validation.errors,
            "n_boundary_loops": validation.n_boundary_loops,
            "n_components": validation.n_components,
            "island_channel_check": island_check,
        },
        "outputs": {
            "figure_png": figure_path.name,
            **{key: value for key, value in outputs.items() if key != "fvcom_prefix"},
        },
    }
    (out_dir / "merak_port_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(
        f"[merak_port] {mesh.n_nodes:,} nodes, {mesh.n_elements:,} elements | "
        f"nested patches {len(edgefx.nested_patches)} | "
        f"min angle {quality['min_angle_deg']:.2f} deg, "
        f"median {quality['median_min_angle_deg']:.2f} deg | "
        f"obtuse {quality['obtuse_count']} | "
        f"rx0 {smooth_report['initial_rx0']:.2f} -> {smooth_report['final_rx0']:.2f}, "
        f"CFL dt {quality['cfl_dt']:.2f} s | "
        f"meshgen {t_mesh:.2f} s | valid={validation.valid}"
    )
    print(f"[merak_port] wrote outputs to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
