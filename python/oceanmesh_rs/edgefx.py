"""Coastal mesh size functions (OceanMesh2D-style EdgeFx)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import _core
from .geodata import GeoData, _as_ring, _normalize_planar_polygons, _polygon_specs_from_shapely


@dataclass(frozen=True)
class RefinementZone:
    """Localized edge-length refinement for a polygon or polyline.

    ``geometry`` may be a Shapely geometry, a GeoJSON geometry/feature
    (dict or string), or a NumPy coordinate array. For raw arrays, use
    ``kind="polygon"`` or ``kind="polyline"`` (closed rings are detected as
    polygons automatically). ``buffer`` is the transition distance outside the
    polygon boundary or polyline corridor (half-width ``0.5 * h_target``).
    ``tag`` is optional metadata for diagnostics.
    """

    geometry: Any
    h_target: float
    buffer: float = 0.0
    kind: str | None = None
    tag: str | None = None

    def __post_init__(self) -> None:
        h = float(self.h_target)
        b = float(self.buffer)
        if not np.isfinite(h) or h <= 0.0:
            raise ValueError("refinement h_target must be positive and finite")
        if not np.isfinite(b) or b < 0.0:
            raise ValueError("refinement buffer must be non-negative and finite")
        if self.kind not in (None, "polygon", "polyline"):
            raise ValueError("refinement kind must be 'polygon', 'polyline', or None")


def _as_polyline(arr: Any) -> np.ndarray:
    pts = np.asarray(arr, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 2:
        raise ValueError("refinement polyline must have shape (n, 2+)")
    pts = np.ascontiguousarray(pts[:, :2])
    if not np.isfinite(pts).all():
        raise ValueError("refinement polyline contains non-finite coordinates")
    keep = [0]
    for i in range(1, len(pts)):
        if not np.allclose(pts[i], pts[keep[-1]]):
            keep.append(i)
    out = np.ascontiguousarray(pts[keep])
    if len(out) < 2:
        raise ValueError("refinement polyline needs at least 2 distinct points")
    return out


def _split_refinement_geometry(
    geometry: Any, kind: str | None
) -> tuple[list[tuple[np.ndarray, list[np.ndarray]]], list[np.ndarray]]:
    if isinstance(geometry, (str, bytes)):
        try:
            decoded = json.loads(geometry)
        except json.JSONDecodeError as exc:
            raise ValueError("refinement GeoJSON string is invalid") from exc
        return _split_refinement_geometry(decoded, kind)
    if isinstance(geometry, dict):
        gtype = str(geometry.get("type", ""))
        if gtype == "FeatureCollection":
            polys: list[tuple[np.ndarray, list[np.ndarray]]] = []
            lines: list[np.ndarray] = []
            for feature in geometry.get("features", []):
                part_polys, part_lines = _split_refinement_geometry(feature, kind)
                polys.extend(part_polys)
                lines.extend(part_lines)
            return polys, lines
        if gtype == "Feature":
            return _split_refinement_geometry(geometry.get("geometry"), kind)
        try:
            from shapely.geometry import shape
        except ImportError as exc:  # pragma: no cover - exercised via extras install
            raise ImportError("GeoJSON refinement zones require the 'geo' extra (shapely)") from exc
        return _split_refinement_geometry(shape(geometry), kind)
    if hasattr(geometry, "geom_type"):
        gtype = str(geometry.geom_type)
        if getattr(geometry, "is_empty", False):
            return [], []
        if gtype in ("Polygon", "MultiPolygon"):
            if kind == "polyline":
                raise ValueError("polygon refinement geometry cannot use kind='polyline'")
            return _polygon_specs_from_shapely(geometry), []
        if gtype in ("LineString", "LinearRing"):
            if kind == "polygon":
                raise ValueError("line refinement geometry cannot use kind='polygon'")
            return [], [_as_polyline(np.asarray(geometry.coords))]
        if gtype == "MultiLineString":
            if kind == "polygon":
                raise ValueError("line refinement geometry cannot use kind='polygon'")
            return [], [_as_polyline(np.asarray(part.coords)) for part in geometry.geoms]
        if gtype == "GeometryCollection":
            polys = []
            lines = []
            for part in geometry.geoms:
                part_polys, part_lines = _split_refinement_geometry(part, kind)
                polys.extend(part_polys)
                lines.extend(part_lines)
            return polys, lines
        raise ValueError(f"unsupported refinement geometry type '{gtype}'")
    arr = np.asarray(geometry, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError("refinement geometry must be a Shapely/GeoJSON object or (n, 2) array")
    arr = np.ascontiguousarray(arr[:, :2])
    if not np.isfinite(arr).all():
        raise ValueError("refinement geometry contains non-finite coordinates")
    resolved_kind = kind
    if resolved_kind is None:
        resolved_kind = "polygon" if len(arr) >= 4 and np.allclose(arr[0], arr[-1]) else "polyline"
    if resolved_kind == "polygon":
        return [(_as_ring(arr), [])], []
    if resolved_kind == "polyline":
        return [], [_as_polyline(arr)]
    raise ValueError("refinement kind must be 'polygon' or 'polyline'")


def _normalize_refinements(refinements: Any | None) -> list[dict[str, Any]]:
    if refinements is None:
        return []
    if isinstance(refinements, (RefinementZone, dict)):
        items = [refinements]
    else:
        try:
            items = list(refinements)
        except TypeError as exc:
            raise TypeError(
                "refinements must be a RefinementZone, dict, or iterable of them"
            ) from exc
    normalized: list[dict[str, Any]] = []
    allowed = {"geometry", "h_target", "buffer", "kind", "tag"}
    for item in items:
        if isinstance(item, RefinementZone):
            zone = item
        elif isinstance(item, dict):
            extra = set(item) - allowed
            if extra:
                raise ValueError(f"unknown refinement keys: {sorted(extra)}")
            if "geometry" not in item or "h_target" not in item:
                raise ValueError("refinement dict requires 'geometry' and 'h_target'")
            zone = RefinementZone(
                geometry=item["geometry"],
                h_target=float(item["h_target"]),
                buffer=float(item.get("buffer", 0.0)),
                kind=item.get("kind"),
                tag=item.get("tag"),
            )
        else:
            raise TypeError(f"unsupported refinement specification: {type(item)!r}")
        polygons, polylines = _split_refinement_geometry(zone.geometry, zone.kind)
        if not polygons and not polylines:
            raise ValueError("refinement geometry is empty")
        normalized.append(
            {
                "zone": zone,
                "polygons": [
                    (ext.ravel().tolist(), [hole.ravel().tolist() for hole in holes])
                    for ext, holes in polygons
                ],
                "polylines": [line.ravel().tolist() for line in polylines],
            }
        )
    return normalized


class EdgeFx:
    """Build and evaluate a gradient-limited coastal mesh size function.

    Parameters mirror the core OceanMesh2D edge-function options:

    ``h0``
        Minimum target edge length in metres (also the grid spacing by default).
    ``max_el``
        Maximum target edge length in metres.
    ``dis``
        Shoreline-distance growth rate (``h = h0 + dis * |distance|``).
    ``wl``
        Number of elements per local wavelength (M2 period by default).
    ``slp``
        Number of elements per topographic length scale
        (``h = 2*pi/slp * depth / |grad z|``).
    ``fs``
        Number of elements across a medial-axis feature width. Negative values
        choose the feature-size count automatically.
    ``ch``
        Horizontal-to-vertical aspect ratio for explicit channel polylines.
    """

    def __init__(
        self,
        geodata: GeoData,
        *,
        h0: float,
        max_el: float | None = None,
        dis: float | None = None,
        fs: float | None = None,
        wl: float | None = None,
        slp: float | None = None,
        ch: float | None = None,
        min_el_ch: float = 100.0,
        period: float | None = None,
        grade: float = 0.20,
        grid_spacing: float | None = None,
        max_iter: int = 0,
        dt: float | None = None,
        min_cr: float = 0.0,
        max_cr: float = 0.5,
        slope_smooth: int = 2,
        channel_buffer: float | None = None,
        channels: list[Any] | None = None,
        feature_grade: float | None = None,
        sanitize_fill: float | None = None,
        refinements: Any | None = None,
    ) -> None:
        if not np.isfinite(h0) or h0 <= 0.0:
            raise ValueError("h0 must be positive and finite")
        if max_el is not None and (not np.isfinite(max_el) or max_el < h0):
            raise ValueError("max_el must be finite and >= h0")
        if not np.isfinite(grade) or grade < 0.0:
            raise ValueError("grade must be finite and non-negative")
        spacing = float(grid_spacing) if grid_spacing is not None else float(h0)
        if not np.isfinite(spacing) or spacing <= 0.0:
            raise ValueError("grid_spacing must be positive and finite")
        if (
            wl is not None or slp is not None or ch is not None or dt is not None
        ) and not geodata.has_elevation:
            raise ValueError("wavelength/slope/channel/CFL sizing requires bathymetry in GeoData")

        self.geodata = geodata
        self.h0 = float(h0)
        self.max_el = None if max_el is None else float(max_el)
        self.grade = float(grade)
        self.spacing = spacing
        self.period = period
        refinement_items = _normalize_refinements(refinements)
        self.refinements = [item["zone"] for item in refinement_items]
        self._components: dict[str, _core.SizeGrid] = {}
        self._base_grid = _core.SizeGrid.from_bounds(*geodata.bounds, spacing)

        elev_values = geodata.elevation_grid(self._base_grid)
        self._elev_grid: _core.SizeGrid | None = None
        if elev_values is not None:
            self._elev_grid = _core.SizeGrid(self._base_grid.x(), self._base_grid.y(), elev_values)

        if dis is not None:
            self._components["dis"] = self._base_grid.shoreline_distance(
                geodata.polygons_flat, self.h0, float(dis), self.max_el
            )
        if wl is not None:
            assert self._elev_grid is not None
            self._components["wl"] = self._base_grid.wavelength(
                self._elev_grid, float(wl), None if period is None else float(period)
            )
        if slp is not None:
            assert self._elev_grid is not None
            self._components["slp"] = self._base_grid.slope(
                self._elev_grid, float(slp), int(slope_smooth)
            )
        if fs is not None:
            fg = self.grade if feature_grade is None else float(feature_grade)
            self._components["fs"] = self._base_grid.feature_size(
                geodata.polygons_flat, self.h0, float(fs), fg
            )
        if ch is not None:
            if channels is None:
                raise ValueError("ch requires explicit `channels` polylines")
            assert self._elev_grid is not None
            flat_lines = [
                np.asarray(line, dtype=np.float64).reshape(-1).tolist() for line in channels
            ]
            buffer = (
                float(channel_buffer)
                if channel_buffer is not None
                else max(3.0 * float(min_el_ch), 2.0 * self.h0)
            )
            self._components["ch"] = self._base_grid.channel(
                self._elev_grid,
                flat_lines,
                float(ch),
                float(min_el_ch),
                buffer,
            )

        fill = (
            float(sanitize_fill)
            if sanitize_fill is not None
            else (self.max_el if self.max_el is not None else self.h0)
        )
        if not self._components:
            grid = self._base_grid.copy()
            grid.sanitize(float(sanitize_fill) if sanitize_fill is not None else self.h0)
        else:
            names = list(self._components)
            grid = self._components[names[0]].copy()
            for name in names[1:]:
                grid = grid.min_with(self._components[name])
            grid.sanitize(fill)

        _, grid_max, _ = grid.stats()
        upper = self.max_el if self.max_el is not None else max(self.h0, float(grid_max))
        grid.clamp_bounds(self.h0, max(upper, self.h0))
        if refinement_items:
            refine_grids = []
            effective_min = self.h0
            for item in refinement_items:
                zone: RefinementZone = item["zone"]
                refine_grids.append(
                    self._base_grid.refinement_zone(
                        background=grid,
                        polygons=item["polygons"],
                        h_target=float(zone.h_target),
                        buffer=float(zone.buffer),
                        polylines=item["polylines"],
                    )
                )
                effective_min = min(effective_min, float(zone.h_target))
            refine = refine_grids[0].copy()
            for rgrid in refine_grids[1:]:
                refine = refine.min_with(rgrid)
            self._components["refine"] = refine
            grid = grid.min_with(refine)
            grid.clamp_bounds(effective_min, max(upper, self.h0))
        self._max_iter = int(max_iter)
        self.gradient_iterations = int(grid.limit_gradient(self.grade, self._max_iter))

        if dt is not None:
            assert self._elev_grid is not None
            grid.limit_cfl(self._elev_grid, float(dt), float(min_cr), float(max_cr))

        self._grid = grid
        self._scale_grid = self.geodata.scale_factor_grid(self._base_grid)
        self.dt = None if dt is None else float(dt)
        self.min_cr = float(min_cr)
        self.max_cr = float(max_cr)
        self.params: dict[str, Any] = {
            "h0": self.h0,
            "max_el": self.max_el,
            "dis": dis,
            "fs": fs,
            "wl": wl,
            "slp": slp,
            "ch": ch,
            "min_el_ch": min_el_ch,
            "period": period,
            "grade": self.grade,
            "spacing": spacing,
            "dt": dt,
            "min_cr": min_cr,
            "max_cr": max_cr,
            "refinements": len(refinement_items),
        }
        self._values_cache: np.ndarray | None = None

    @property
    def grid(self) -> _core.SizeGrid:
        """The underlying Rust sizing grid."""
        return self._grid

    @property
    def nx(self) -> int:
        return int(self._grid.nx)

    @property
    def ny(self) -> int:
        return int(self._grid.ny)

    @property
    def x(self) -> np.ndarray:
        return np.asarray(self._grid.x(), dtype=np.float64)

    @property
    def y(self) -> np.ndarray:
        return np.asarray(self._grid.y(), dtype=np.float64)

    @property
    def values(self) -> np.ndarray:
        if self._values_cache is None:
            self._values_cache = np.asarray(self._grid.values(), dtype=np.float64).reshape(
                self.ny, self.nx
            )
        return self._values_cache

    @property
    def scale_factor_values(self) -> np.ndarray:
        """Local projection scale factor ``k`` on the sizing grid (1 for planar)."""
        return np.asarray(self._scale_grid.values(), dtype=np.float64).reshape(self.ny, self.nx)

    def scale_factor(self, points: Any) -> Any:
        """Sample the local projection scale factor ``k(x, y)`` at metric points."""
        pts = np.asarray(points, dtype=np.float64)
        single = pts.ndim == 1
        flat = pts.reshape(-1, 2)
        vals = np.asarray(self._scale_grid.interpolate(flat[:, 0], flat[:, 1]), dtype=np.float64)
        return float(vals[0]) if single else vals

    @property
    def elevation(self) -> np.ndarray | None:
        if self._elev_grid is None:
            return None
        return np.asarray(self._elev_grid.values(), dtype=np.float64).reshape(self.ny, self.nx)

    @property
    def component_names(self) -> list[str]:
        return list(self._components)

    def component(self, name: str) -> np.ndarray:
        if name not in self._components:
            raise KeyError(f"unknown edge-function component '{name}'")
        return np.asarray(self._components[name].values(), dtype=np.float64).reshape(
            self.ny, self.nx
        )

    def stats(self) -> dict[str, float]:
        vmin, vmax, mean = self._grid.stats()
        return {"min": float(vmin), "max": float(vmax), "mean": float(mean)}

    def sample(self, points: Any) -> Any:
        pts = np.asarray(points, dtype=np.float64)
        single = pts.ndim == 1
        flat = pts.reshape(-1, 2)
        vals = np.asarray(self._grid.interpolate(flat[:, 0], flat[:, 1]), dtype=np.float64)
        return float(vals[0]) if single else vals

    def __call__(self, points: Any) -> Any:
        return self.sample(points)

    def _clone_with_grid(self, grid: _core.SizeGrid) -> EdgeFx:
        obj = object.__new__(EdgeFx)
        obj.__dict__.update(self.__dict__)
        obj._grid = grid
        obj._values_cache = None
        return obj

    def blend(self, other: EdgeFx, weight: float) -> EdgeFx:
        """Linear blend with another EdgeFx on the same sizing grid."""
        grid = self._grid.blend(other.grid, float(weight))
        return self._clone_with_grid(grid)

    def nest_inside(self, nested: EdgeFx, mask: Any | None = None) -> EdgeFx:
        """Replace sizes inside a nested domain mask with another EdgeFx."""
        if isinstance(mask, GeoData):
            polygons_flat = mask.polygons_flat
        elif mask is None:
            polygons_flat = self.geodata.polygons_flat
        else:
            specs = _normalize_planar_polygons(mask)
            polygons_flat = [
                (ext.ravel().tolist(), [h.ravel().tolist() for h in holes]) for ext, holes in specs
            ]
        grid = self._grid.nest_inside(nested.grid, polygons_flat)
        return self._clone_with_grid(grid)

    def __repr__(self) -> str:
        stats = self.stats()
        active = ",".join(self.component_names) or "constant"
        return (
            f"EdgeFx(components=[{active}], h0={self.h0:g}, "
            f"min={stats['min']:.2f}, max={stats['max']:.2f})"
        )
