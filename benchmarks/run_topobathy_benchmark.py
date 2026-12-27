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
        "bbox": (105.74, -6.14, 106.04, -5.86),
        "contour_level": 0.0,
        "raster_resolution": 0.00035,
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
    }
}


def _inputs(args: argparse.Namespace) -> tuple[str, str]:
    demnas = args.demnas_dir or os.environ.get("DEMNAS_DIR")
    batnas = args.batnas_dir or os.environ.get("BATNAS_DIR")
    if not demnas:
        raise SystemExit("provide --demnas-dir or set DEMNAS_DIR")
    if not batnas:
        raise SystemExit("provide --batnas-dir or set BATNAS_DIR")
    return demnas, batnas


def run_single(args: argparse.Namespace) -> dict[str, Any]:
    from oceanmesh_rs import EdgeFx, GeoData, MeshGen
    from oceanmesh_rs.rasters import normalize_raster_sources

    demnas, batnas = _inputs(args)
    demnas_count = len(normalize_raster_sources(demnas))
    batnas_count = len(normalize_raster_sources(batnas))
    preset = PRESETS[args.resolution]
    bbox = tuple(float(v) for v in preset["bbox"])

    t0 = time.perf_counter()
    geodata = GeoData.from_files(
        bbox,
        topo_path=demnas,
        bathy_path=batnas,
        contour_level=float(preset["contour_level"]),
        raster_resolution=float(preset["raster_resolution"]),
        max_raster_pixels=int(preset["max_raster_pixels"]),
        blend_level=float(preset["blend_level"]),
        blend_half_width=float(preset["blend_half_width"]),
        simplify_tolerance=float(preset["simplify_tolerance"]),
        pinch_buffer=1e-7,
    )
    t_geodata = time.perf_counter() - t0

    t1 = time.perf_counter()
    edgefx = EdgeFx(
        geodata,
        h0=float(preset["h0"]),
        max_el=float(preset["max_el"]),
        wl=float(preset["wl"]),
        dis=float(preset["dis"]),
        grade=float(preset["grade"]),
    )
    t_edgefx = time.perf_counter() - t1

    t2 = time.perf_counter()
    mesh = MeshGen(
        geodata,
        edgefx,
        max_iter=int(preset["max_iter"]),
        seed=int(preset["seed"]),
        max_points=1_500_000,
        title="Merak–Anyer (northern Sunda Strait) DEMNAS/BATNAS topobathy benchmark",
    ).generate()
    t_mesh = time.perf_counter() - t2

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
    return {
        "region": "merak_anyer_demnas",
        "resolution": args.resolution,
        "data_source": "topobathy (DEMNAS + BATNAS)",
        "sources": {
            "demnas_sources": demnas_count,
            "batnas_sources": batnas_count,
            "raster_resolution_deg": float(preset["raster_resolution"]),
            "contour_level_m": float(preset["contour_level"]),
        },
        "bbox_lonlat": list(bbox),
        "parameters": {
            "h0_m": float(preset["h0"]),
            "max_el_m": float(preset["max_el"]),
            "wl": float(preset["wl"]),
            "dis": float(preset["dis"]),
            "grade": float(preset["grade"]),
            "max_iter": int(preset["max_iter"]),
            "seed": int(preset["seed"]),
            "max_rx0": float(preset["max_rx0"]),
            "smooth_iter": int(preset["smooth_iter"]),
        },
        "timings_s": {
            "geodata": t_geodata,
            "edgefx": t_edgefx,
            "meshgen": t_mesh,
            "bathymetry_smoothing": t_smooth,
            "io_three_formats": t_io,
            "total_wall": t_geodata + t_edgefx + t_mesh + t_smooth + t_io,
        },
        "meshgen_wall_s": t_mesh,
        "throughput_elements_per_s": mesh.n_elements / t_mesh if t_mesh > 0 else float("inf"),
        "peak_rss_mb": peak_rss_mb(),
        "io_total_mb": io_bytes / 1e6,
        "mesh": {
            "n_nodes": mesh.n_nodes,
            "n_elements": mesh.n_elements,
            "n_open_nodestrings": len(mesh.open_nodestrings),
            "n_land_nodestrings": len(mesh.land_nodestrings),
            "z_min_m": float(mesh.z.min()),
            "z_max_m": float(mesh.z.max()),
            "size_min_m": float(edgefx.values.min()),
            "size_max_m": float(edgefx.values.max()),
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
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", choices=sorted(PRESETS), default="high")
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
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--single",
        "--resolution",
        args.resolution,
    ]
    if args.demnas_dir:
        cmd.extend(["--demnas-dir", args.demnas_dir])
    if args.batnas_dir:
        cmd.extend(["--batnas-dir", args.batnas_dir])
    print(f"[benchmark] merak_anyer_demnas / {args.resolution} ...", flush=True)
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError("no output from topobathy benchmark child")
    record = json.loads(lines[-1])
    print(
        f"  nodes={record['mesh']['n_nodes']:,} elements={record['mesh']['n_elements']:,} "
        f"meshgen={record['meshgen_wall_s']:.2f}s rss={record['peak_rss_mb']:.1f}MB "
        f"min_angle={record['quality']['min_angle_deg']:.2f} "
        f"valid={record['validation']['valid']}",
        flush=True,
    )

    environment = collect_environment("topobathy (DEMNAS + BATNAS)")
    payload = {"environment": environment, "records": [record]}
    json_text = json.dumps(payload, indent=2) + "\n"
    markdown = format_markdown([record], environment)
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
