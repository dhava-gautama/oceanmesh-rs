#!/usr/bin/env python3
"""Benchmark the high-resolution Merak–Anyer DEMNAS + BATNAS topobathy preset.

Raw DEMNAS/BATNAS tiles are never committed. Point the runner at local
GeoTIFF tiles, VRTs, globs, or directories with ``--demnas-dir`` /
``--batnas-dir`` or the ``DEMNAS_DIR`` / ``BATNAS_DIR`` environment variables.
Each case runs in a fresh Python subprocess so peak RSS is measured with
``getrusage(RUSAGE_SELF)``; recorded artifacts are scrubbed for IPv4 addresses,
local paths, usernames, and hostnames before writing.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from run_benchmarks import (
    DEFAULT_OUT,
    assert_metadata_clean,
    collect_environment,
    peak_rss_mb,
)

PRESETS: dict[str, dict[str, Any]] = {
    "high": {
        "region": "merak_anyer_demnas",
        "data_source": "topobathy (DEMNAS + BATNAS)",
        "bbox": (105.74, -6.14, 106.04, -5.86),
        "contour_level": 0.0,
        "raster_resolution": 0.00035,
        "fine_raster_bbox": (105.965, -5.955, 106.020, -5.910),
        "fine_raster_resolution": 0.0001,
        "fine_simplify_tolerance": 0.00005,
        "max_raster_pixels": 4_000_000,
        "blend_level": 0.0,
        "blend_half_width": 2.0,
        "simplify_tolerance": 0.00035,
        "h0": 60.0,
        "max_el": 3000.0,
        "wl": 60.0,
        "dis": 0.17,
        "grade": 0.20,
        "max_iter": 16,
        "seed": 42,
        "max_rx0": 0.25,
        "smooth_iter": 400,
    },
    "merak_port": {
        "region": "merak_port_nested",
        "data_source": "topobathy (DEMNAS + BATNAS) + nested refinements",
        "bbox": (105.55, -6.25, 106.15, -5.75),
        "contour_level": 0.0,
        "raster_resolution": 0.0005,
        "fine_raster_bbox": (105.962, -5.962, 106.020, -5.908),
        "fine_raster_resolution": 0.0001,
        "fine_simplify_tolerance": 0.00005,
        "max_raster_pixels": 4_000_000,
        "blend_level": 0.0,
        "blend_half_width": 2.0,
        "simplify_tolerance": 0.0003,
        "h0": 900.0,
        "max_el": 2800.0,
        "wl": 60.0,
        "dis": 0.12,
        "grade": 0.20,
        "max_iter": 18,
        "seed": 42,
        "max_rx0": 0.25,
        "smooth_iter": 400,
        "fv_iterations": 6,
        "port_h_target": 35.0,
        "port_buffer": 500.0,
        "corridor_h_target": 140.0,
        "corridor_buffer": 400.0,
        "port_polygon": [
            [105.974, -5.950],
            [106.008, -5.950],
            [106.008, -5.920],
            [105.974, -5.920],
        ],
        "ferry_corridor": [
            [105.998, -5.938],
            [105.955, -5.932],
            [105.905, -5.915],
            [105.855, -5.898],
            [105.805, -5.882],
            [105.758, -5.868],
        ],
        "breakwater": [
            [105.983, -5.947],
            [105.991, -5.948],
            [105.999, -5.947],
        ],
        "named_open_boundaries": [
            ("south_sunda_strait", [[105.55, -6.25], [106.15, -6.25]]),
            ("west_sunda_strait", [[105.55, -6.25], [105.55, -5.75]]),
            ("north_java_sea", [[105.55, -5.75], [106.15, -5.75]]),
            ("east_banten_bay", [[106.15, -6.25], [106.15, -5.75]]),
        ],
    },
}


def _inputs(args: argparse.Namespace) -> tuple[str, str]:
    demnas = args.demnas_dir or os.environ.get("DEMNAS_DIR")
    batnas = args.batnas_dir or os.environ.get("BATNAS_DIR")
    if not demnas:
        raise SystemExit("provide --demnas-dir or set DEMNAS_DIR")
    if not batnas:
        raise SystemExit("provide --batnas-dir or set BATNAS_DIR")
    return demnas, batnas


def _build_inputs(preset: dict[str, Any]) -> tuple[Any, Any, Any, list[Any]]:
    import numpy as np
    from oceanmesh_rs.edgefx import RefinementZone
    from oceanmesh_rs.geodata import ConstraintLine, OpenBoundary

    open_boundaries = None
    if "named_open_boundaries" in preset:
        open_boundaries = [
            OpenBoundary(np.asarray(points, dtype=np.float64), label=label)
            for label, points in preset["named_open_boundaries"]
        ]
    constraints = None
    if "breakwater" in preset:
        constraints = [
            ConstraintLine(
                points=np.asarray(preset["breakwater"], dtype=np.float64),
                tag="merak_breakwater",
            )
        ]
    refinements = None
    if "port_polygon" in preset or "ferry_corridor" in preset:
        refinements = []
        if "port_polygon" in preset:
            refinements.append(
                RefinementZone(
                    geometry=np.asarray(preset["port_polygon"], dtype=np.float64),
                    h_target=float(preset["port_h_target"]),
                    buffer=float(preset["port_buffer"]),
                    kind="polygon",
                    tag="merak_port_pulau_merak_besar",
                    crs="EPSG:4326",
                )
            )
        if "ferry_corridor" in preset:
            refinements.append(
                RefinementZone(
                    geometry=np.asarray(preset["ferry_corridor"], dtype=np.float64),
                    h_target=float(preset["corridor_h_target"]),
                    buffer=float(preset["corridor_buffer"]),
                    kind="polyline",
                    tag="merak_bakauheni_ferry_corridor",
                    crs="EPSG:4326",
                )
            )
    return open_boundaries, constraints, refinements, []


def run_single(args: argparse.Namespace) -> dict[str, Any]:
    from oceanmesh_rs import EdgeFx, GeoData, MeshGen
    from oceanmesh_rs.rasters import normalize_raster_sources

    demnas, batnas = _inputs(args)
    demnas_count = len(normalize_raster_sources(demnas))
    batnas_count = len(normalize_raster_sources(batnas))
    resolution = args.resolution[0] if isinstance(args.resolution, list) else args.resolution
    preset = PRESETS[resolution]
    bbox = tuple(float(v) for v in preset["bbox"])
    open_boundaries, constraints, refinements, _ = _build_inputs(preset)

    raster_windows = None
    if "fine_raster_bbox" in preset:
        raster_windows = [
            {
                "bbox": tuple(float(v) for v in preset["fine_raster_bbox"]),
                "resolution": float(preset["fine_raster_resolution"]),
                "simplify_tolerance": float(preset["fine_simplify_tolerance"]),
            }
        ]
    t0 = time.perf_counter()
    geodata = GeoData.from_files(
        bbox,
        topo_path=demnas,
        bathy_path=batnas,
        contour_level=float(preset["contour_level"]),
        raster_resolution=float(preset["raster_resolution"]),
        raster_windows=raster_windows,
        max_raster_pixels=int(preset["max_raster_pixels"]),
        blend_level=float(preset["blend_level"]),
        blend_half_width=float(preset["blend_half_width"]),
        simplify_tolerance=float(preset["simplify_tolerance"]),
        open_boundaries=open_boundaries,
        constraints=constraints,
        pinch_buffer=1e-7,
    )
    t_geodata = time.perf_counter() - t0

    edgefx_kwargs: dict[str, Any] = {
        "h0": float(preset["h0"]),
        "max_el": float(preset["max_el"]),
        "wl": float(preset["wl"]),
        "dis": float(preset["dis"]),
        "grade": float(preset["grade"]),
    }
    if refinements is not None:
        edgefx_kwargs["refinements"] = refinements
        edgefx_kwargs["nested"] = True

    t1 = time.perf_counter()
    edgefx = EdgeFx(geodata, **edgefx_kwargs)
    t_edgefx = time.perf_counter() - t1

    t2 = time.perf_counter()
    mesh = MeshGen(
        geodata,
        edgefx,
        max_iter=int(preset["max_iter"]),
        seed=int(preset["seed"]),
        max_points=1_500_000,
        title=preset["region"] + " DEMNAS/BATNAS topobathy benchmark",
    ).generate()
    t_mesh = time.perf_counter() - t2

    t_fv = 0.0
    fv_report = None
    if "fv_iterations" in preset:
        t_fv0 = time.perf_counter()
        fv_report = mesh.optimize_fv(max_iter=int(preset["fv_iterations"]))
        mesh.sample_bathymetry(geodata)
        t_fv = time.perf_counter() - t_fv0

    t3 = time.perf_counter()
    smoothing = mesh.smooth_bathymetry(
        max_rx0=float(preset["max_rx0"]), max_iter=int(preset["smooth_iter"])
    )
    t_smooth = time.perf_counter() - t3

    t4 = time.perf_counter()
    io_bytes = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for name, writer in (
            ("bench.14", mesh.write_fort14),
            ("bench.gr3", mesh.write_gr3),
            ("bench.2dm", mesh.write_2dm),
        ):
            path = tmp_path / name
            writer(path)
            io_bytes += path.stat().st_size
    t_io = time.perf_counter() - t4

    quality = mesh.quality()
    validation = mesh.validate()
    parameters: dict[str, Any] = {
        "h0_m": float(preset["h0"]),
        "max_el_m": float(preset["max_el"]),
        "wl": float(preset["wl"]),
        "dis": float(preset["dis"]),
        "grade": float(preset["grade"]),
        "max_iter": int(preset["max_iter"]),
        "seed": int(preset["seed"]),
        "max_rx0": float(preset["max_rx0"]),
        "smooth_iter": int(preset["smooth_iter"]),
    }
    if "fine_raster_resolution" in preset:
        parameters["fine_raster_resolution_deg"] = float(preset["fine_raster_resolution"])
    if refinements is not None:
        parameters.update(
            {
                "nested_patches": len(edgefx.nested_patches),
                "port_h_target_m": float(preset["port_h_target"]),
                "port_buffer_m": float(preset["port_buffer"]),
                "corridor_h_target_m": float(preset["corridor_h_target"]),
                "corridor_buffer_m": float(preset["corridor_buffer"]),
                "fv_iterations": int(preset["fv_iterations"]),
            }
        )
    timings: dict[str, Any] = {
        "geodata": t_geodata,
        "edgefx": t_edgefx,
        "meshgen": t_mesh,
        "bathymetry_smoothing": t_smooth,
        "io_three_formats": t_io,
        "total_wall": t_geodata + t_edgefx + t_mesh + t_fv + t_smooth + t_io,
    }
    if "fv_iterations" in preset:
        timings["fv_optimize_and_resample"] = t_fv
    record: dict[str, Any] = {
        "region": preset.get("region", "merak_anyer_demnas"),
        "resolution": resolution,
        "data_source": preset.get("data_source", "topobathy (DEMNAS + BATNAS)"),
        "sources": {
            "demnas_sources": demnas_count,
            "batnas_sources": batnas_count,
            "raster_resolution_deg": float(preset["raster_resolution"]),
            "raster_windows": list(geodata.raster_windows),
            "contour_level_m": float(preset["contour_level"]),
        },
        "bbox_lonlat": list(bbox),
        "parameters": parameters,
        "timings_s": timings,
        "meshgen_wall_s": t_mesh,
        "throughput_elements_per_s": mesh.n_elements / t_mesh if t_mesh > 0 else float("inf"),
        "peak_rss_mb": peak_rss_mb(),
        "io_total_mb": io_bytes / 1e6,
        "mesh": {
            "n_nodes": mesh.n_nodes,
            "n_elements": mesh.n_elements,
            "n_open_nodestrings": len(mesh.open_nodestrings),
            "n_land_nodestrings": len(mesh.land_nodestrings),
            "open_boundary_labels": sorted(
                {ns.label for ns in mesh.open_nodestrings if ns.label is not None}
            ),
            "z_min_m": float(mesh.z.min()),
            "z_max_m": float(mesh.z.max()),
            "size_min_m": float(edgefx.stats()["min"]),
            "size_max_m": float(edgefx.stats()["max"]),
        },
        "quality": quality,
        "bathymetry_smoothing": smoothing,
        "validation": {
            "valid": validation.valid,
            "errors": validation.errors,
            "n_boundary_loops": validation.n_boundary_loops,
            "n_components": validation.n_components,
        },
    }
    if fv_report is not None:
        record["fv_optimize"] = fv_report
    if refinements is not None:
        record["nested"] = {
            "n_patches": len(edgefx.nested_patches),
            "patches": [
                {
                    "bbox": list(patch["bbox"]),
                    "spacing_m": float(patch["spacing"]),
                    "kind": patch["kind"],
                    "tag": patch["tag"],
                }
                for patch in edgefx.nested_patches
            ],
        }
    return record


def format_markdown(records: list[dict[str, Any]], environment: dict[str, Any]) -> str:
    memory = environment.get("memory_gb")
    memory_text = f"{memory:.1f} GB" if isinstance(memory, (int, float)) else "unknown"
    lines = [
        "# oceanmesh-rs DEMNAS topobathy benchmark results",
        "",
        f"Generated: {environment['timestamp_utc']}",
        "",
        f"- OS kernel: `{environment['os']} {environment['os_release']}` "
        f"({environment['architecture']})",
        f"- CPU: `{environment['cpu_model']}` ({environment['logical_cpus']} logical vCPUs)",
        f"- Memory: {memory_text}",
        f"- Python: `{environment['python_version']}`",
        f"- rustc: `{environment['rustc_version']}`",
        f"- oceanmesh_rs: `{environment['oceanmesh_rs_version']}`",
        f"- Rust profile: `{environment['rust_profile']}`",
        "",
        "| Region | Resolution | h0 (m) | Sources | Nodes | Elements | GeoData (s) "
        "| MeshGen wall (s) | Smooth (s) | Throughput (elem/s) | Peak RSS (MB) "
        "| Min angle (deg) | Median min angle (deg) | rx0 | CFL dt (s) | Mean quality | Valid |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: "
        "| ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in records:
        q = r["quality"]
        sources = r["sources"]
        source_label = f"{sources['demnas_sources']} DEMNAS + {sources['batnas_sources']} BATNAS"
        lines.append(
            f"| {r['region']} | {r['resolution']} | {r['parameters']['h0_m']:.0f} | "
            f"{source_label} | {r['mesh']['n_nodes']:,} | {r['mesh']['n_elements']:,} | "
            f"{r['timings_s']['geodata']:.3f} | {r['meshgen_wall_s']:.3f} | "
            f"{r['timings_s']['bathymetry_smoothing']:.3f} | "
            f"{r['throughput_elements_per_s']:,.0f} | {r['peak_rss_mb']:.1f} | "
            f"{q['min_angle_deg']:.2f} | {q['median_min_angle_deg']:.2f} | "
            f"{q['rx0']:.2f} | {q['cfl_dt']:.2f} | {q['mean_quality']:.3f} | "
            f"{'yes' if r['validation']['valid'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            "Notes:",
            "",
            "- Raw DEMNAS/BATNAS tiles are read windowed and decimated to the configured",
            "  raster resolution; the domain is the 0 m blended topobathy contour.",
            "- `MeshGen wall` is `MeshGen.generate()`; bathymetry smoothing runs",
            "  afterwards and is timed separately. `rx0` and `CFL dt` are reported after",
            "  smoothing (`rx0 <= max_rx0 = 0.25`, `CFL dt` from the shortest edge and",
            "  maximum depth).",
            "- `Peak RSS` is measured per case in a fresh subprocess via `getrusage`.",
            "- Both DEMNAS presets read a 0.0001° (~11 m) local raster window around the",
            "  Merak Port / Pulau Merak Besar channel on top of the regional mosaic.",
            "- `merak_port_nested` adds nested 35 m (port basin) and 140 m (ferry corridor)",
            "  refinement patches, named open boundaries, a breakwater PSLG constraint, and",
            "  finite-volume orthogonality optimization before bathymetry smoothing.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resolution",
        nargs="+",
        choices=sorted(PRESETS),
        default=["high"],
        help="one or more presets to benchmark (default: high)",
    )
    parser.add_argument("--demnas-dir", default=None)
    parser.add_argument("--batnas-dir", default=None)
    parser.add_argument("--output", default=str(DEFAULT_OUT))
    parser.add_argument("--single", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.single:
        print(json.dumps(run_single(args)))
        return 0

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for resolution in args.resolution:
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--single",
            "--resolution",
            resolution,
        ]
        if args.demnas_dir:
            cmd.extend(["--demnas-dir", args.demnas_dir])
        if args.batnas_dir:
            cmd.extend(["--batnas-dir", args.batnas_dir])
        print(f"[benchmark] {PRESETS[resolution]['region']} / {resolution} ...", flush=True)
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
        lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
        if not lines:
            raise RuntimeError("no output from topobathy benchmark child")
        record = json.loads(lines[-1])
        records.append(record)
        print(
            f"  nodes={record['mesh']['n_nodes']:,} elements={record['mesh']['n_elements']:,} "
            f"meshgen={record['meshgen_wall_s']:.2f}s rss={record['peak_rss_mb']:.1f}MB "
            f"min_angle={record['quality']['min_angle_deg']:.2f} "
            f"valid={record['validation']['valid']}",
            flush=True,
        )

    environment = collect_environment("topobathy (DEMNAS + BATNAS)")
    payload = {"environment": environment, "records": records}
    json_text = json.dumps(payload, indent=2) + "\n"
    markdown = format_markdown(records, environment)
    allowed_kernel = (str(environment["os"]), str(environment["os_release"]))
    assert_metadata_clean(json_text, allowed_kernel=allowed_kernel)
    assert_metadata_clean(markdown, allowed_kernel=allowed_kernel)
    json_path = output_dir / "topobathy_benchmarks.json"
    md_path = output_dir / "topobathy_benchmarks.md"
    json_path.write_text(json_text)
    md_path.write_text(markdown + "\n")
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
