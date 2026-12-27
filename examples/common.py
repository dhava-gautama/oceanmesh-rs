"""Shared helpers for the Sunda Strait / Banten showcase examples."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

from oceanmesh_rs import EdgeFx, GeoData, Mesh, MeshGen
from oceanmesh_rs.plotting import plot_mesh, plot_quality, plot_size_function

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"


def resolve_region(
    region: str, fallback_bbox: tuple[float, float, float, float]
) -> tuple[tuple[float, float, float, float], Path, Path, str]:
    """Prefer full public data in data/processed, falling back to the repo fixture."""
    meta_path = PROCESSED_DIR / f"{region}_metadata.json"
    land_path = PROCESSED_DIR / f"{region}_land.geojson"
    bathy_path = PROCESSED_DIR / f"{region}_bathy.tif"
    if meta_path.exists() and land_path.exists() and bathy_path.exists():
        meta = json.loads(meta_path.read_text())
        bbox = tuple(float(v) for v in meta["bbox_lonlat"])
        return bbox, land_path, bathy_path, f"full public dataset ({meta['bathy_description']})"
    return (
        fallback_bbox,
        FIXTURE_DIR / "sunda_banten_land.geojson",
        FIXTURE_DIR / "sunda_banten_bathy.tif",
        "clipped Sunda/Banten fixture in tests/fixtures",
    )


def run_showcase(
    *,
    region: str,
    stem: str,
    title: str,
    bbox: tuple[float, float, float, float],
    land_path: Path,
    bathy_path: Path,
    data_label: str,
    h0: float,
    max_el: float,
    wl: float,
    dis: float,
    grade: float,
    max_iter: int,
    seed: int,
    out_dir: Path,
    make_plots: bool,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    geodata = GeoData.from_files(bbox, land_path, bathy_path)
    t_geodata = time.perf_counter() - t0

    t1 = time.perf_counter()
    edgefx = EdgeFx(
        geodata,
        h0=h0,
        max_el=max_el,
        dis=dis,
        wl=wl,
        grade=grade,
    )
    t_edgefx = time.perf_counter() - t1

    t2 = time.perf_counter()
    mesh: Mesh = MeshGen(
        geodata,
        edgefx,
        max_iter=max_iter,
        seed=seed,
        max_points=1_500_000,
        title=title,
    ).generate()
    t_mesh = time.perf_counter() - t2

    t3 = time.perf_counter()
    mesh.write_fort14(out_dir / f"{stem}.fort.14")
    mesh.write_gr3(out_dir / f"{stem}.gr3")
    mesh.write_2dm(out_dir / f"{stem}.2dm")
    mesh.write_msh(out_dir / f"{stem}.msh")
    mesh.write_swan_boundary(out_dir / f"{stem}_open.swan")
    t_write = time.perf_counter() - t3

    quality = mesh.quality()
    validation = mesh.validate()
    if make_plots:
        plot_mesh(
            mesh,
            color_by="z",
            title=f"{title} — bathymetry",
            save=out_dir / f"{stem}_mesh.png",
        )
        plot_size_function(
            edgefx,
            save=out_dir / f"{stem}_size_function.png",
        )
        plot_quality(mesh, save=out_dir / f"{stem}_quality.png")

    summary = {
        "region": region,
        "title": title,
        "data": data_label,
        "bbox_lonlat": list(bbox),
        "parameters": {
            "h0_m": h0,
            "max_el_m": max_el,
            "wl_elements_per_wavelength": wl,
            "dis": dis,
            "grade": grade,
            "max_iter": max_iter,
            "seed": seed,
        },
        "timings_s": {
            "geodata": t_geodata,
            "edgefx": t_edgefx,
            "meshgen": t_mesh,
            "write_io": t_write,
            "total": t_geodata + t_edgefx + t_mesh + t_write,
        },
        "mesh": {
            "n_nodes": mesh.n_nodes,
            "n_elements": mesh.n_elements,
            "n_open_nodestrings": len(mesh.open_nodestrings),
            "n_land_nodestrings": len(mesh.land_nodestrings),
            "total_area_m2": mesh.total_area(),
            "z_min_m": float(mesh.z.min()),
            "z_max_m": float(mesh.z.max()),
        },
        "quality": quality,
        "validation": {
            "valid": validation.valid,
            "errors": validation.errors,
            "n_boundary_loops": validation.n_boundary_loops,
            "n_components": validation.n_components,
        },
    }
    (out_dir / f"{stem}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"[{region}] {mesh.n_nodes:,} nodes, {mesh.n_elements:,} elements | "
        f"min angle {quality['min_angle_deg']:.2f} deg, "
        f"median {quality['median_min_angle_deg']:.2f} deg, "
        f"mean quality {quality['mean_quality']:.3f} | "
        f"meshgen {t_mesh:.2f} s | valid={validation.valid}"
    )
    print(f"[{region}] outputs written to {out_dir}")
    return summary
