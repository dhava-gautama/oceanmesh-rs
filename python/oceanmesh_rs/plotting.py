"""Lightweight matplotlib diagnostics for domains, size functions, and meshes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .edgefx import EdgeFx
from .export import _triangle_metrics
from .geodata import GeoData
from .msh import Mesh


def _axes(ax: Any, figsize: tuple[float, float]) -> tuple[Any, Any]:
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax


def _unit_scale(span: float) -> tuple[float, str]:
    if span > 5000.0:
        return 1000.0, "km"
    return 1.0, "m"


def _finalize(fig: Any, ax: Any, save: str | Path | None, show: bool, dpi: int) -> None:
    import matplotlib.pyplot as plt

    if save is not None:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()


def plot_domain(
    geodata: GeoData,
    ax: Any = None,
    *,
    figsize: tuple[float, float] = (9, 7),
    linewidth: float = 1.0,
    title: str | None = None,
    save: str | Path | None = None,
    show: bool = False,
    dpi: int = 150,
) -> tuple[Any, Any]:
    """Plot water-domain rings and open-boundary lines."""
    fig, ax = _axes(ax, figsize)
    b = geodata.bounds
    scale, unit = _unit_scale(max(b[2] - b[0], b[3] - b[1]))
    for idx, ring in enumerate(geodata.land_or_water_rings):
        pts = np.vstack([ring, ring[0]]) / scale
        ax.plot(
            pts[:, 0], pts[:, 1], color="#2b2b2b", lw=linewidth, label="land" if idx == 0 else None
        )
    for idx, line in enumerate(geodata.open_boundaries_m):
        pts = np.asarray(line) / scale
        ax.plot(
            pts[:, 0],
            pts[:, 1],
            color="#1f77b4",
            lw=linewidth + 1.0,
            label="open" if idx == 0 else None,
        )
    ax.set_aspect("equal")
    ax.set_xlabel(f"x ({unit})")
    ax.set_ylabel(f"y ({unit})")
    ax.set_title(title or "Water domain")
    if geodata.land_or_water_rings or geodata.open_boundaries_m:
        ax.legend(loc="best")
    ax.grid(alpha=0.2)
    _finalize(fig, ax, save, show, dpi)
    return fig, ax


def plot_size_function(
    edgefx: EdgeFx,
    ax: Any = None,
    *,
    figsize: tuple[float, float] = (10, 7),
    cmap: str = "viridis_r",
    log: bool = True,
    vmin: float | None = None,
    vmax: float | None = None,
    title: str | None = None,
    save: str | Path | None = None,
    show: bool = False,
    dpi: int = 150,
) -> tuple[Any, Any]:
    """Plot the final size-function grid with domain boundaries overlaid."""
    import matplotlib.colors as mcolors

    fig, ax = _axes(ax, figsize)
    xs = edgefx.x
    ys = edgefx.y
    vals = edgefx.values
    b = edgefx.geodata.bounds
    scale, unit = _unit_scale(max(b[2] - b[0], b[3] - b[1]))
    finite = vals[np.isfinite(vals)]
    lo = float(finite.min()) if vmin is None else vmin
    hi = float(finite.max()) if vmax is None else vmax
    kwargs: dict[str, Any] = {"shading": "auto", "cmap": cmap}
    if log and lo > 0 and hi > lo:
        kwargs["norm"] = mcolors.LogNorm(vmin=lo, vmax=hi)
    else:
        kwargs["vmin"] = lo
        kwargs["vmax"] = hi
    mesh = ax.pcolormesh(xs / scale, ys / scale, vals, **kwargs)
    cb = fig.colorbar(mesh, ax=ax)
    cb.set_label("target edge length (m)")
    for ring in edgefx.geodata.land_or_water_rings:
        pts = ring / scale
        ax.plot(pts[:, 0], pts[:, 1], color="black", lw=0.8)
    for line in edgefx.geodata.open_boundaries_m:
        pts = line / scale
        ax.plot(pts[:, 0], pts[:, 1], color="#1f77b4", lw=1.8)
    ax.set_aspect("equal")
    ax.set_xlabel(f"x ({unit})")
    ax.set_ylabel(f"y ({unit})")
    active = ", ".join(edgefx.component_names) or "constant"
    ax.set_title(title or f"Size function ({active}; h0={edgefx.h0:g} m)")
    _finalize(fig, ax, save, show, dpi)
    return fig, ax


def plot_mesh(
    mesh: Mesh,
    ax: Any = None,
    *,
    color_by: str = "z",
    cmap: str = "viridis",
    show_boundaries: bool = True,
    linewidth: float = 0.25,
    figsize: tuple[float, float] = (10, 8),
    title: str | None = None,
    colorbar: bool = True,
    save: str | Path | None = None,
    show: bool = False,
    dpi: int = 150,
) -> tuple[Any, Any]:
    """Plot a triangular mesh colored by bathymetry, quality, or min angle."""
    import matplotlib.tri as mtri

    fig, ax = _axes(ax, figsize)
    x = mesh.x
    y = mesh.y
    scale, unit = _unit_scale(max(float(x.max() - x.min()), float(y.max() - y.min())))
    triang = mtri.Triangulation(x / scale, y / scale, mesh.elements.astype(np.int32))
    min_angle, quality = _triangle_metrics(mesh)
    cbar_label = "bed elevation z (m)"
    if color_by == "quality":
        mesh_plot = ax.tripcolor(
            triang, facecolors=quality, cmap=cmap, shading="flat", vmin=0.0, vmax=1.0
        )
        cbar_label = "triangle quality"
    elif color_by == "min_angle":
        mesh_plot = ax.tripcolor(
            triang, facecolors=min_angle, cmap=cmap, shading="flat", vmin=0.0, vmax=60.0
        )
        cbar_label = "minimum angle (deg)"
    elif color_by == "z":
        if float(np.ptp(mesh.z)) == 0.0:
            mesh_plot = ax.tripcolor(
                triang, facecolors=np.zeros(len(mesh.elements)), cmap=cmap, shading="flat"
            )
        else:
            mesh_plot = ax.tripcolor(triang, mesh.z, cmap=cmap, shading="gouraud")
    else:
        raise ValueError("color_by must be one of 'z', 'quality', or 'min_angle'")
    ax.triplot(triang, color="#333333", lw=linewidth, alpha=0.35)
    if show_boundaries:
        bset = set()
        for a, b in mesh.boundary_edges:
            bset.add((min(int(a), int(b)), max(int(a), int(b))))
        for ns in mesh.nodestrings:
            if len(ns.nodes) < 2:
                continue
            pts = mesh.nodes[ns.nodes] / scale
            a, b = int(ns.nodes[0]), int(ns.nodes[-1])
            closed = (min(a, b), max(a, b)) in bset
            if closed:
                pts = np.vstack([pts, pts[0]])
            if ns.tag == "open":
                ax.plot(pts[:, 0], pts[:, 1], color="#0072B2", lw=1.6, label="open")
            else:
                ax.plot(pts[:, 0], pts[:, 1], color="#222222", lw=0.9, label="land")
        handles, labels = ax.get_legend_handles_labels()
        unique = dict(zip(labels, handles, strict=False))
        if unique:
            ax.legend(unique.values(), unique.keys(), loc="best")
    if colorbar:
        cb = fig.colorbar(mesh_plot, ax=ax)
        cb.set_label(cbar_label)
    ax.set_aspect("equal")
    ax.set_xlabel(f"x ({unit})")
    ax.set_ylabel(f"y ({unit})")
    ax.set_title(title or f"{mesh.title} ({mesh.n_nodes:,} nodes, {mesh.n_elements:,} elements)")
    _finalize(fig, ax, save, show, dpi)
    return fig, ax


def plot_quality(
    mesh: Mesh,
    ax: Any = None,
    *,
    figsize: tuple[float, float] = (11, 4),
    bins: int = 40,
    save: str | Path | None = None,
    show: bool = False,
    dpi: int = 150,
) -> tuple[Any, Any]:
    """Histogram minimum angles and normalized triangle quality."""
    import matplotlib.pyplot as plt

    min_angle, quality = _triangle_metrics(mesh)
    q = mesh.quality()
    if ax is None:
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        ax_angle, ax_quality = axes
    else:
        fig = ax.figure
        ax_angle = ax
        ax_quality = None
    ax_angle.hist(min_angle, bins=bins, color="#4C78A8", edgecolor="white", lw=0.3)
    ax_angle.axvline(30.0, color="#D62728", ls="--", lw=1.2, label="30 deg")
    ax_angle.axvline(60.0, color="#2CA02C", ls=":", lw=1.2, label="ideal 60 deg")
    ax_angle.set_xlabel("minimum triangle angle (deg)")
    ax_angle.set_ylabel("count")
    ax_angle.set_title(
        f"Angles: min={q['min_angle_deg']:.1f}, median={q['median_min_angle_deg']:.1f}"
    )
    ax_angle.legend(loc="upper left")
    if ax_quality is not None:
        ax_quality.hist(quality, bins=bins, color="#72B7B2", edgecolor="white", lw=0.3)
        ax_quality.axvline(0.5, color="#D62728", ls="--", lw=1.2, label="0.5")
        ax_quality.set_xlabel("normalized triangle quality (equilateral = 1)")
        ax_quality.set_ylabel("count")
        ax_quality.set_title(
            f"Quality: mean={q['mean_quality']:.3f}, median={q['median_quality']:.3f}"
        )
        ax_quality.legend(loc="upper left")
    fig.tight_layout()
    _finalize(fig, ax_angle, save, show, dpi)
    return fig, ax_angle if ax is not None else (ax_angle, ax_quality)
