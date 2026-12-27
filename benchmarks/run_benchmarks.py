#!/usr/bin/env python3
"""Reproducible Sunda Strait / Banten mesh-generation benchmark suite.

Each benchmark configuration runs in a fresh Python subprocess so peak RSS is
measured accurately for that case. The parent aggregates results into JSON,
Markdown, and an optional diagnostic PNG.

Example (from the repository root, after fetching public data):

    .venv/bin/python examples/fetch_public_data.py --region sunda
    .venv/bin/python examples/fetch_public_data.py --region banten
    .venv/bin/python benchmarks/run_benchmarks.py --data auto --summary

Recorded metadata is restricted to hardware/OS/runtime fields (CPU model,
logical vCPUs, RAM, OS kernel, Python, rustc). The runner refuses to write
artifacts containing IPv4 addresses, local paths, usernames, or hostnames.
"""

from __future__ import annotations

import argparse
import contextlib
import getpass
import json
import os
import platform
import re
import resource
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
DEFAULT_OUT = REPO_ROOT / "benchmarks" / "results"

REGIONS: dict[str, dict[str, Any]] = {
    "sunda": {
        "title": "Sunda Strait (Selat Sunda) multi-island benchmark",
        "fixture_bbox": (105.05, -6.95, 106.65, -5.70),
    },
    "banten": {
        "title": "Banten coastal waters benchmark",
        "fixture_bbox": (105.55, -6.75, 106.65, -5.75),
    },
}

RESOLUTIONS: dict[str, dict[str, float]] = {
    "coarse": {"h0": 1500.0, "max_el": 5000.0, "max_iter": 12},
    "medium": {"h0": 800.0, "max_el": 3200.0, "max_iter": 14},
    "high": {"h0": 350.0, "max_el": 2000.0, "max_iter": 14},
}


def peak_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return usage / (1024.0 * 1024.0)
    return usage / 1024.0


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "unknown"


def _memory_gb() -> float | None:
    try:
        with open("/proc/meminfo", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    kb = float(line.split()[1])
                    return round(kb / (1024.0 * 1024.0), 1)
    except (OSError, ValueError, IndexError):
        pass
    return None


def _rustc_version() -> str:
    candidates: list[str] = []
    if os.environ.get("RUSTC"):
        candidates.append(os.environ["RUSTC"])
    rustup_rustc = Path.home() / ".cargo" / "bin" / "rustc"
    if rustup_rustc.exists():
        candidates.append(str(rustup_rustc))
    which_rustc = shutil.which("rustc")
    if which_rustc:
        candidates.append(which_rustc)
    for candidate in candidates:
        try:
            proc = subprocess.run(
                [candidate, "--version"], capture_output=True, text=True, check=True, timeout=10
            )
            version = proc.stdout.strip()
            if version:
                return version
        except (OSError, subprocess.SubprocessError):
            continue
    return "unknown"


_IPV4_RE = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")
_LOCAL_PATH_RE = re.compile(
    r"(?:/(?:home|Users)/[^/\s]+|/(?:mnt)/[a-z]/|[A-Za-z]:\\Users\\[^\\\s]+)"
)
_USER_AT_HOST_RE = re.compile(r"\b[A-Za-z0-9._-]+@[A-Za-z0-9.-]+")


def assert_metadata_clean(text: str, allowed_kernel: tuple[str, str] | None = None) -> None:
    """Refuse to write benchmark artifacts containing IPs, paths, users, or hosts.

    OS kernel release strings can resemble IPv4 addresses (e.g. 6.6.114.1), so
    the explicitly collected kernel token is exempted before scanning; every
    other string is checked for any IPv4-shaped token.
    """
    scrubbed = text
    if allowed_kernel is not None:
        os_name, kernel_release = allowed_kernel
        scrubbed = scrubbed.replace(f"{os_name} {kernel_release}", "<os-kernel>")
        scrubbed = scrubbed.replace(kernel_release, "<os-kernel>")
    if _IPV4_RE.search(scrubbed):
        raise RuntimeError("benchmark metadata contains an IPv4 address; refusing to write")
    if _LOCAL_PATH_RE.search(scrubbed):
        raise RuntimeError("benchmark metadata contains a local filesystem path; refusing to write")
    if _USER_AT_HOST_RE.search(scrubbed):
        raise RuntimeError("benchmark metadata contains a user@host token; refusing to write")
    sensitive: list[str] = []
    with contextlib.suppress(Exception):
        sensitive.append(getpass.getuser())
    with contextlib.suppress(Exception):
        sensitive.append(socket.gethostname().split(".")[0])
    for value in sensitive:
        if len(value) >= 3:
            token = re.compile(rf"(?<![A-Za-z0-9-]){re.escape(value)}(?![A-Za-z0-9-])", re.I)
            if token.search(scrubbed):
                raise RuntimeError(
                    "benchmark metadata contains a local username or hostname; refusing to write"
                )


def collect_environment(data_source_mode: str) -> dict[str, Any]:
    import oceanmesh_rs

    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "os": platform.system(),
        "os_release": platform.release(),
        "architecture": platform.machine(),
        "cpu_model": _cpu_model(),
        "logical_cpus": os.cpu_count(),
        "memory_gb": _memory_gb(),
        "python_version": platform.python_version(),
        "rustc_version": _rustc_version(),
        "oceanmesh_rs_version": getattr(oceanmesh_rs, "__version__", "unknown"),
        "rust_profile": "release (lto = thin, codegen-units = 1)",
        "data_source_mode": data_source_mode,
    }


def resolve_data(
    region: str, data_mode: str
) -> tuple[tuple[float, float, float, float], Path, Path, str]:
    full_ready = all(
        (PROCESSED_DIR / name).exists()
        for name in (f"{region}_metadata.json", f"{region}_land.geojson", f"{region}_bathy.tif")
    )
    if data_mode in {"auto", "full"} and full_ready:
        meta = json.loads((PROCESSED_DIR / f"{region}_metadata.json").read_text())
        return (
            tuple(float(v) for v in meta["bbox_lonlat"]),
            PROCESSED_DIR / f"{region}_land.geojson",
            PROCESSED_DIR / f"{region}_bathy.tif",
            "full",
        )
    if data_mode == "full":
        raise FileNotFoundError(
            f"full {region} data missing; run examples/fetch_public_data.py --region {region}"
        )
    return (
        REGIONS[region]["fixture_bbox"],
        FIXTURE_DIR / "sunda_banten_land.geojson",
        FIXTURE_DIR / "sunda_banten_bathy.tif",
        "fixture",
    )


def run_single(args: argparse.Namespace) -> dict[str, Any]:
    from oceanmesh_rs import EdgeFx, GeoData, MeshGen

    region = args.region
    resolution = args.resolution
    preset = RESOLUTIONS[resolution]
    bbox, land_path, bathy_path, data_source = resolve_data(region, args.data)

    t0 = time.perf_counter()
    geodata = GeoData.from_files(bbox, land_path, bathy_path)
    t_geodata = time.perf_counter() - t0

    t1 = time.perf_counter()
    edgefx = EdgeFx(
        geodata,
        h0=float(preset["h0"]),
        max_el=float(preset["max_el"]),
        dis=0.12,
        wl=60.0,
        grade=0.2,
    )
    t_edgefx = time.perf_counter() - t1

    t2 = time.perf_counter()
    mesh = MeshGen(
        geodata,
        edgefx,
        max_iter=int(preset["max_iter"]),
        seed=42,
        max_points=1_500_000,
        title=REGIONS[region]["title"],
    ).generate()
    t_mesh = time.perf_counter() - t2

    t3 = time.perf_counter()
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
    t_io = time.perf_counter() - t3

    quality = mesh.quality()
    validation = mesh.validate()
    record: dict[str, Any] = {
        "region": region,
        "resolution": resolution,
        "data_source": data_source,
        "bbox_lonlat": list(bbox),
        "parameters": {
            "h0_m": float(preset["h0"]),
            "max_el_m": float(preset["max_el"]),
            "wl": 60.0,
            "dis": 0.12,
            "grade": 0.2,
            "max_iter": int(preset["max_iter"]),
            "seed": 42,
        },
        "timings_s": {
            "geodata": t_geodata,
            "edgefx": t_edgefx,
            "meshgen": t_mesh,
            "io_three_formats": t_io,
            "total_wall": t_geodata + t_edgefx + t_mesh + t_io,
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
        },
        "quality": quality,
        "validation": {
            "valid": validation.valid,
            "errors": validation.errors,
            "n_boundary_loops": validation.n_boundary_loops,
            "n_components": validation.n_components,
        },
    }
    return record


def format_markdown(records: list[dict[str, Any]], environment: dict[str, Any]) -> str:
    memory = environment.get("memory_gb")
    memory_text = f"{memory:.1f} GB" if isinstance(memory, (int, float)) else "unknown"
    lines = [
        "# oceanmesh-rs benchmark results",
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
        "| Region | Resolution | h0 (m) | Data | Nodes | Elements | MeshGen wall (s) "
        "| Throughput (elem/s) | Peak RSS (MB) | Min angle (deg) "
        "| Median min angle (deg) | Mean quality | Valid |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    order = {"coarse": 0, "medium": 1, "high": 2}
    for r in sorted(records, key=lambda x: (x["region"], order.get(x["resolution"], 9))):
        q = r["quality"]
        lines.append(
            f"| {r['region']} | {r['resolution']} | {r['parameters']['h0_m']:.0f} | "
            f"{r['data_source']} | {r['mesh']['n_nodes']:,} | {r['mesh']['n_elements']:,} | "
            f"{r['meshgen_wall_s']:.3f} | {r['throughput_elements_per_s']:,.0f} | "
            f"{r['peak_rss_mb']:.1f} | {q['min_angle_deg']:.2f} | "
            f"{q['median_min_angle_deg']:.2f} | {q['mean_quality']:.3f} | "
            f"{'yes' if r['validation']['valid'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            "Notes:",
            "",
            "- `MeshGen wall` is the end-to-end `MeshGen.generate()` time (constrained",
            "  DistMesh relaxation, cleanup, topology validation, and bathymetry",
            "  interpolation). `GeoData` loading and `EdgeFx` sizing are timed separately",
            "  in `benchmarks.json`.",
            "- `Throughput` = elements / MeshGen wall seconds.",
            "- `Peak RSS` is measured per case in a fresh subprocess via `getrusage`.",
            "- Domains use the full GEBCO_2020 / GSHHG data fetched by",
            "  `examples/fetch_public_data.py` when present; otherwise the clipped",
            "  repository fixture is used and labelled `fixture`.",
            "",
        ]
    )
    return "\n".join(lines)


def plot_results(records: list[dict[str, Any]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    regions = sorted({r["region"] for r in records})
    resolutions = ["coarse", "medium", "high"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    width = 0.8 / max(len(regions), 1)
    for ri, region in enumerate(regions):
        xs, times, through, quality = [], [], [], []
        for res in resolutions:
            rec = next(
                (r for r in records if r["region"] == region and r["resolution"] == res),
                None,
            )
            if rec is None:
                continue
            xs.append(res)
            times.append(rec["meshgen_wall_s"])
            through.append(rec["throughput_elements_per_s"])
            quality.append(rec["quality"]["median_min_angle_deg"])
        positions = np.arange(len(xs)) + ri * width
        axes[0].bar(positions, times, width=width, label=region)
        axes[1].bar(positions, through, width=width, label=region)
        axes[2].bar(positions, quality, width=width, label=region)
        for ax in axes:
            ax.set_xticks(np.arange(len(xs)) + width * (len(regions) - 1) / 2)
            ax.set_xticklabels(xs)
    axes[0].set_ylabel("MeshGen wall time (s)")
    axes[0].set_yscale("log")
    axes[0].set_title("Runtime")
    axes[1].set_ylabel("Elements / second")
    axes[1].set_yscale("log")
    axes[1].set_title("Throughput")
    axes[2].set_ylabel("Median minimum angle (deg)")
    axes[2].set_title("Quality")
    axes[0].legend()
    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", choices=sorted(REGIONS) + ["all"], default="all")
    parser.add_argument("--resolution", choices=sorted(RESOLUTIONS) + ["all"], default="all")
    parser.add_argument("--data", choices=["auto", "full", "fixture"], default="auto")
    parser.add_argument("--output", default=str(DEFAULT_OUT))
    parser.add_argument("--plot", action="store_true", help="write benchmark PNG plot")
    parser.add_argument("--summary", action="store_true", help="print Markdown summary")
    parser.add_argument("--single", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.single:
        record = run_single(args)
        print(json.dumps(record))
        return 0

    regions = list(REGIONS) if args.region == "all" else [args.region]
    resolutions = list(RESOLUTIONS) if args.resolution == "all" else [args.resolution]
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    for region in regions:
        for resolution in resolutions:
            print(f"[benchmark] {region} / {resolution} ...", flush=True)
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--single",
                "--region",
                region,
                "--resolution",
                resolution,
                "--data",
                args.data,
            ]
            proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
            lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
            if not lines:
                raise RuntimeError(f"no output from benchmark child for {region}/{resolution}")
            record = json.loads(lines[-1])
            records.append(record)
            print(
                f"  nodes={record['mesh']['n_nodes']:,} elements={record['mesh']['n_elements']:,} "
                f"meshgen={record['meshgen_wall_s']:.2f}s "
                f"rss={record['peak_rss_mb']:.1f}MB "
                f"min_angle={record['quality']['min_angle_deg']:.2f} "
                f"valid={record['validation']['valid']}",
                flush=True,
            )

    environment = collect_environment(args.data)
    payload = {"environment": environment, "records": records}
    json_path = output_dir / "benchmarks.json"
    md_path = output_dir / "benchmarks.md"
    json_text = json.dumps(payload, indent=2) + "\n"
    markdown = format_markdown(records, environment)
    allowed_kernel = (str(environment["os"]), str(environment["os_release"]))
    assert_metadata_clean(json_text, allowed_kernel=allowed_kernel)
    assert_metadata_clean(markdown, allowed_kernel=allowed_kernel)
    json_path.write_text(json_text)
    md_path.write_text(markdown + "\n")
    if args.plot:
        plot_results(records, output_dir / "benchmark_plot.png")
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")
    if args.summary:
        print()
        print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
