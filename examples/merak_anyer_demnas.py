#!/usr/bin/env python3
"""High-resolution Merak–Anyer (northern Sunda Strait) topobathy mesh.

The example blends detailed DEMNAS topographic/topobathy tiles (land and
intertidal zone, ~8 m native resolution) with BATNAS offshore bathymetry
(~185 m native resolution), extracts the water domain from an elevation
contour (``0.0`` m for the shoreline or e.g. ``+10.0`` m for inundation), and
generates a graded mesh from ``h0`` metres nearshore to ``max_el`` (2–3 km)
offshore.

Raw DEMNAS/BATNAS tiles are not committed. Point the script at local sources
(a single GeoTIFF, a directory of tiles, a glob, or a ``.vrt``) with
``--demnas-dir`` / ``--batnas-dir`` or the ``DEMNAS_DIR`` / ``BATNAS_DIR``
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
from oceanmesh_rs.plotting import plot_mesh, plot_quality
from oceanmesh_rs.rasters import normalize_raster_sources

try:
    from .common import assert_separated_island
except ImportError:  # run as a direct script from examples/
    from common import assert_separated_island

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BBOX = (105.74, -6.14, 106.04, -5.86)
DEFAULT_ZOOM = (105.88, -6.10, 106.04, -5.90)
DEFAULT_FINE_BBOX = (105.965, -5.955, 106.020, -5.910)
MERAK_ISLAND_LONLAT = (105.989, -5.9339)
MERAK_CHANNEL_LONLAT = (105.9975, -5.9355)


def save_diagnostic_figure(
    mesh: Any,
    geodata: GeoData,
    figure_path: Path,
    zoom_bbox: tuple[float, float, float, float],
    smooth_report: dict[str, Any],
) -> None:
    """Write a two-panel figure: full domain plus zoomed nearshore mesh."""
    import matplotlib.pyplot as plt

    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=(15, 6.2), constrained_layout=True)
    plot_mesh(
        mesh,
        ax=ax_full,
        color_by="z",
        show_boundaries=True,
        linewidth=0.12,
        title=(
            f"Merak–Anyer topobathy mesh ({mesh.n_nodes:,} nodes, {mesh.n_elements:,} elements)"
        ),
    )
    plot_mesh(
        mesh,
        ax=ax_zoom,
        color_by="z",
        show_boundaries=False,
        linewidth=0.35,
        title="Nearshore zoom (Merak–Anyer)",
    )

    span = max(
        float(mesh.x.max() - mesh.x.min()),
        float(mesh.y.max() - mesh.y.min()),
    )
    scale = 1000.0 if span > 5000.0 else 1.0
    corners = geodata.to_metric(
        np.asarray([[zoom_bbox[0], zoom_bbox[1]], [zoom_bbox[2], zoom_bbox[3]]], dtype=np.float64)
    )
    xmin, xmax = float(corners[:, 0].min()), float(corners[:, 0].max())
    ymin, ymax = float(corners[:, 1].min()), float(corners[:, 1].max())
    ax_zoom.set_xlim(xmin / scale, xmax / scale)
    ax_zoom.set_ylim(ymin / scale, ymax / scale)

    q = mesh.quality()
    annotation = (
        f"min angle {q['min_angle_deg']:.1f}° (median {q['median_min_angle_deg']:.1f}°)\n"
        f"rx0 ≤ {smooth_report['final_rx0']:.2f}, CFL dt {q['cfl_dt']:.2f} s"
    )
    for ax, label in ((ax_full, "(a)"), (ax_zoom, "(b)")):
        ax.text(
            0.01,
            0.99,
            label,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontweight="bold",
            bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none"},
        )
    ax_zoom.text(
        0.99,
        0.01,
        annotation,
        transform=ax_zoom.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
    )
    fig.savefig(figure_path, dpi=180, bbox_inches="tight")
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
    parser.add_argument("--zoom-bbox", nargs=4, type=float, default=list(DEFAULT_ZOOM))
    parser.add_argument("--contour-level", type=float, default=0.0)
    parser.add_argument("--raster-resolution", type=float, default=0.00035)
    parser.add_argument("--fine-bbox", nargs=4, type=float, default=list(DEFAULT_FINE_BBOX))
    parser.add_argument("--fine-raster-resolution", type=float, default=0.0001)
    parser.add_argument("--fine-simplify-tolerance", type=float, default=0.00005)
    parser.add_argument("--no-fine-window", action="store_true")
    parser.add_argument("--max-raster-pixels", type=int, default=4_000_000)
    parser.add_argument("--blend-level", type=float, default=0.0)
    parser.add_argument("--blend-half-width", type=float, default=2.0)
    parser.add_argument("--simplify-tolerance", type=float, default=0.00035)
    parser.add_argument("--h0", type=float, default=60.0, help="nearshore edge length (m)")
    parser.add_argument("--max-el", type=float, default=3000.0, help="offshore edge length (m)")
    parser.add_argument("--wl", type=float, default=60.0, help="elements per M2 wavelength")
    parser.add_argument("--dis", type=float, default=0.17, help="shoreline-distance growth rate")
    parser.add_argument("--grade", type=float, default=0.20, help="size-function gradient limit")
    parser.add_argument("--max-iter", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-rx0", type=float, default=0.25)
    parser.add_argument("--smooth-iter", type=int, default=400)
    parser.add_argument("--out", default=str(REPO_ROOT / "examples" / "output" / "merak_anyer"))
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
    zoom_bbox = tuple(float(v) for v in args.zoom_bbox)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    raster_window_specs: list[dict[str, Any]] = []
    if not args.no_fine_window and args.fine_raster_resolution > 0.0:
        fw = [float(v) for v in args.fine_bbox]
        clamped = (
            max(bbox[0], min(fw[0], fw[2])),
            max(bbox[1], min(fw[1], fw[3])),
            min(bbox[2], max(fw[0], fw[2])),
            min(bbox[3], max(fw[1], fw[3])),
        )
        if clamped[2] > clamped[0] and clamped[3] > clamped[1]:
            raster_window_specs.append(
                {
                    "bbox": clamped,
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
        pinch_buffer=1e-7,
    )
    t_geodata = time.perf_counter() - t0

    t1 = time.perf_counter()
    edgefx = EdgeFx(
        geodata,
        h0=args.h0,
        max_el=args.max_el,
        wl=args.wl,
        dis=args.dis,
        grade=args.grade,
    )
    t_edgefx = time.perf_counter() - t1

    t2 = time.perf_counter()
    mesh = MeshGen(
        geodata,
        edgefx,
        max_iter=args.max_iter,
        seed=args.seed,
        title="Merak–Anyer (northern Sunda Strait) DEMNAS/BATNAS topobathy mesh",
    ).generate()
    t_mesh = time.perf_counter() - t2

    t3 = time.perf_counter()
    smooth_report = mesh.smooth_bathymetry(max_rx0=args.max_rx0, max_iter=args.smooth_iter)
    t_smooth = time.perf_counter() - t3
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
    island_check = None
    if (
        bbox[0] <= MERAK_ISLAND_LONLAT[0] <= bbox[2]
        and bbox[1] <= MERAK_ISLAND_LONLAT[1] <= bbox[3]
        and bbox[0] <= MERAK_CHANNEL_LONLAT[0] <= bbox[2]
        and bbox[1] <= MERAK_CHANNEL_LONLAT[1] <= bbox[3]
    ):
        island_check = assert_separated_island(
            mesh, geodata, MERAK_ISLAND_LONLAT, MERAK_CHANNEL_LONLAT
        )

    t4 = time.perf_counter()
    lonlat = mesh.to_lonlat()
    outputs = {
        "fort14": "merak_anyer.fort.14",
        "gr3": "merak_anyer.gr3",
        "ugrid": "merak_anyer_ugrid.nc",
        "fvcom_prefix": "merak_anyer_fvcom",
        "mike21": "merak_anyer.mesh",
        "sms_2dm": "merak_anyer.2dm",
        "gmsh": "merak_anyer.msh",
        "triangle_prefix": "merak_anyer_swan",
        "ww3_obc": "merak_anyer.obc",
        "swan_boundary": "merak_anyer_open.swan",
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
    t_write = time.perf_counter() - t4

    figure_path = Path(args.figure) if args.figure else out_dir / "merak_anyer_demnas_mesh.png"
    if not args.no_plots:
        save_diagnostic_figure(mesh, geodata, figure_path, zoom_bbox, smooth_report)
        plot_quality(mesh, save=out_dir / "merak_anyer_quality.png")

    summary = {
        "title": mesh.title,
        "bbox_lonlat": list(bbox),
        "zoom_bbox_lonlat": list(zoom_bbox),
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
            "max_iter": args.max_iter,
            "seed": args.seed,
            "max_rx0": args.max_rx0,
            "smooth_iter": args.smooth_iter,
            "fine_raster_resolution_deg": args.fine_raster_resolution,
        },
        "timings_s": {
            "geodata": t_geodata,
            "edgefx": t_edgefx,
            "meshgen": t_mesh,
            "bathymetry_smoothing": t_smooth,
            "write_io": t_write,
            "total": t_geodata + t_edgefx + t_mesh + t_smooth + t_write,
        },
        "mesh": {
            "n_nodes": mesh.n_nodes,
            "n_elements": mesh.n_elements,
            "n_open_nodestrings": len(mesh.open_nodestrings),
            "n_land_nodestrings": len(mesh.land_nodestrings),
            "total_area_m2": mesh.total_area(),
            "z_min_m": float(mesh.z.min()),
            "z_max_m": float(mesh.z.max()),
            "size_min_m": float(edgefx.values.min()),
            "size_max_m": float(edgefx.values.max()),
        },
        "quality": quality,
        "bathymetry_smoothing": smooth_report,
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
    (out_dir / "merak_anyer_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(
        f"[merak_anyer] {mesh.n_nodes:,} nodes, {mesh.n_elements:,} elements | "
        f"min angle {quality['min_angle_deg']:.2f} deg, "
        f"median {quality['median_min_angle_deg']:.2f} deg | "
        f"rx0 {smooth_report['initial_rx0']:.2f} -> {smooth_report['final_rx0']:.2f}, "
        f"CFL dt {quality['cfl_dt']:.2f} s | "
        f"meshgen {t_mesh:.2f} s | valid={validation.valid}"
    )
    print(f"[merak_anyer] wrote outputs to {out_dir}")
    if not validation.valid:
        raise SystemExit("generated mesh failed topology validation")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
