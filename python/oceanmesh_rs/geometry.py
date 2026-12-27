"""Vectorized geometry and gradient-limiting helpers."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import _core
from .geodata import GeoData, _normalize_planar_polygons


def _polygons_payload(polygons: Any) -> list[tuple[list[float], list[list[float]]]]:
    if isinstance(polygons, GeoData):
        return polygons.polygons_flat
    specs = _normalize_planar_polygons(polygons)
    return [
        (ext.ravel().tolist(), [hole.ravel().tolist() for hole in holes]) for ext, holes in specs
    ]


def _points_array(points: Any) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("points must have shape (n, 2)")
    return np.ascontiguousarray(pts)


def inpoly(points: Any, polygons: Any, parallel: bool = True) -> np.ndarray:
    """Vectorized point-in-polygon test supporting holes and multi-island domains.

    Boundary points are treated as inside.
    """
    pts = _points_array(points)
    out = _core.inpoly(pts, _polygons_payload(polygons), parallel)
    return np.asarray(out, dtype=bool)


def dpoly(points: Any, polygons: Any, parallel: bool = True) -> np.ndarray:
    """Signed distance to the domain boundary (negative inside water)."""
    pts = _points_array(points)
    out = _core.dpoly(pts, _polygons_payload(polygons), parallel)
    return np.asarray(out, dtype=np.float64)


def limgrad(x: Any, y: Any, h: Any, grade: float, max_iter: int = 0) -> np.ndarray:
    """Enforce ``|grad h| <= grade`` on a regular grid.

    Parameters
    ----------
    x, y:
        Strictly increasing 1-D coordinate axes (metres).
    h:
        2-D array of shape ``(len(y), len(x))``.
    grade:
        Maximum allowable gradient (dimensionless rise/run).
    max_iter:
        Optional iteration cap; ``0`` selects an automatic bound.
    """
    xs = np.ascontiguousarray(np.asarray(x, dtype=np.float64).ravel())
    ys = np.ascontiguousarray(np.asarray(y, dtype=np.float64).ravel())
    hv = np.asarray(h, dtype=np.float64)
    if hv.shape != (len(ys), len(xs)):
        raise ValueError(f"h must have shape ({len(ys)}, {len(xs)})")
    if not np.isfinite(hv).all():
        raise ValueError("h must contain only finite values")
    flat = np.ascontiguousarray(hv.ravel())
    out = _core.limgrad_grid(xs, ys, flat, float(grade), int(max_iter))
    return np.asarray(out, dtype=np.float64).reshape(hv.shape)
