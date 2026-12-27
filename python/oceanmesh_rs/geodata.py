"""Geospatial preprocessing for oceanmesh-rs.

Heavy vector/raster I/O is kept in Python using standard wheel packages
(``pyogrio``/``shapely``, ``rasterio``, ``pyproj``). All meshing and sizing
numerics run in the Rust extension on a local metric projection.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import _core
from .rasters import (
    blend_topobathy,
    contour_water_geometry,
    normalize_raster_sources,
    read_raster_mosaic,
    source_min_resolution_deg,
)

PolygonSpec = tuple[np.ndarray, list[np.ndarray]]
Bounds = tuple[float, float, float, float]


@dataclass(frozen=True)
class ConstraintLine:
    """A polyline hard-constraint (breakline) with an optional group tag."""

    points: np.ndarray
    tag: str = "constraint"
    crs: Any | None = None


@dataclass(frozen=True)
class OpenBoundary:
    """An open-boundary polyline with an optional segment label."""

    geometry: Any
    label: str | None = None
    crs: Any | None = None


def _as_constraint_line(coords: Any) -> np.ndarray:
    pts = np.asarray(coords, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 2:
        raise ValueError("constraint polyline must have shape (n, 2+)")
    pts = np.ascontiguousarray(pts[:, :2])
    if not np.isfinite(pts).all():
        raise ValueError("constraint polyline contains non-finite coordinates")
    keep = [0]
    for i in range(1, len(pts)):
        if not np.allclose(pts[i], pts[keep[-1]]):
            keep.append(i)
    out = np.ascontiguousarray(pts[keep])
    if len(out) < 2:
        raise ValueError("constraint polyline needs at least 2 distinct points")
    return out


def _geojson_constraint_lines(obj: Any) -> list[np.ndarray]:
    if isinstance(obj, (str, bytes)):
        try:
            return _geojson_constraint_lines(json.loads(obj))
        except json.JSONDecodeError as exc:
            raise ValueError("constraint GeoJSON string is invalid") from exc
    if isinstance(obj, dict):
        gtype = str(obj.get("type", ""))
        if gtype == "FeatureCollection":
            lines: list[np.ndarray] = []
            for feature in obj.get("features", []):
                lines.extend(_geojson_constraint_lines(feature))
            return lines
        if gtype == "Feature":
            return _geojson_constraint_lines(obj.get("geometry"))
        if gtype == "LineString":
            return [_as_constraint_line(obj.get("coordinates"))]
        if gtype == "MultiLineString":
            return [_as_constraint_line(part) for part in obj.get("coordinates", [])]
        if gtype == "GeometryCollection":
            lines = []
            for geom in obj.get("geometries", []):
                lines.extend(_geojson_constraint_lines(geom))
            return lines
        raise ValueError(f"unsupported constraint GeoJSON type '{gtype}'")
    if hasattr(obj, "geom_type"):
        gtype = str(obj.geom_type)
        if getattr(obj, "is_empty", False):
            return []
        if gtype in ("LineString", "LinearRing"):
            return [_as_constraint_line(np.asarray(obj.coords))]
        if gtype == "MultiLineString":
            return [_as_constraint_line(np.asarray(part.coords)) for part in obj.geoms]
        if gtype == "GeometryCollection":
            lines = []
            for part in obj.geoms:
                lines.extend(_geojson_constraint_lines(part))
            return lines
        raise ValueError(f"unsupported constraint geometry type '{gtype}'")
    return [_as_constraint_line(obj)]


def _normalize_constraint_item(item: Any) -> list[tuple[np.ndarray, str, Any]]:
    if isinstance(item, ConstraintLine):
        return [(_as_constraint_line(item.points), str(item.tag), item.crs)]
    if isinstance(item, dict):
        crs = item.get("crs")
        if "geometry" in item:
            tag = item.get("tag", item.get("group", "constraint"))
            return [(line, str(tag), crs) for line in _geojson_constraint_lines(item["geometry"])]
        return [(line, "constraint", crs) for line in _geojson_constraint_lines(item)]
    if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], str):
        return [(line, item[1], None) for line in _geojson_constraint_lines(item[0])]
    return [(line, "constraint", None) for line in _geojson_constraint_lines(item)]


def _normalize_constraints(constraints: Any | None) -> list[tuple[np.ndarray, str, Any]]:
    if constraints is None:
        return []
    if (
        isinstance(constraints, (ConstraintLine, np.ndarray, str))
        or hasattr(constraints, "geom_type")
        or isinstance(constraints, dict)
    ):
        items = [constraints]
    elif isinstance(constraints, (list, tuple)):
        if len(constraints) == 0:
            return []

        def _is_point(value: Any) -> bool:
            return (
                isinstance(value, (list, tuple, np.ndarray))
                and len(value) == 2
                and all(
                    isinstance(v, (int, float, np.number)) and not isinstance(v, bool)
                    for v in value
                )
            )

        items = [constraints] if all(_is_point(v) for v in constraints) else list(constraints)
    else:
        items = list(constraints)
    out: list[tuple[np.ndarray, str, Any]] = []
    for item in items:
        out.extend(_normalize_constraint_item(item))
    if not out:
        raise ValueError("constraints produced no polyline geometry")
    return out


def _is_wgs84_crs(crs: Any) -> bool:
    if crs is None:
        return True
    text = str(crs).strip().upper()
    return text in {"EPSG:4326", "WGS84", "WGS 84", "CRS84", "OGC:CRS84", "4326"}


def _reproject_constraint_line(line: np.ndarray, source_crs: Any, target_crs: Any) -> np.ndarray:
    if source_crs is None or target_crs is None:
        raise ValueError("constraint CRS reprojection requires a target projection")
    if _is_wgs84_crs(source_crs) == _is_wgs84_crs(target_crs) and str(source_crs) == str(
        target_crs
    ):
        return np.ascontiguousarray(line, dtype=np.float64)
    try:
        from pyproj import CRS, Transformer
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "pyproj is required for constraint CRS reprojection; install oceanmesh-rs[geo]"
        ) from exc
    transformer = Transformer.from_crs(
        CRS.from_user_input(source_crs), CRS.from_user_input(target_crs), always_xy=True
    )
    x, y = transformer.transform(line[:, 0], line[:, 1])
    out = np.column_stack([x, y])
    if not np.isfinite(out).all():
        raise ValueError("constraint reprojection produced non-finite coordinates")
    return np.ascontiguousarray(out, dtype=np.float64)


def _as_ring(coords: Any) -> np.ndarray:
    arr = np.asarray(coords, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError("polygon ring must have shape (n, 2+)")
    arr = np.ascontiguousarray(arr[:, :2])
    if len(arr) > 1 and np.allclose(arr[0], arr[-1]):
        arr = arr[:-1]
    if len(arr) < 3:
        raise ValueError("polygon ring must contain at least 3 distinct vertices")
    if not np.isfinite(arr).all():
        raise ValueError("polygon ring contains non-finite coordinates")
    return np.ascontiguousarray(arr)


def _polygon_specs_from_shapely(geom: Any) -> list[PolygonSpec]:
    """Convert a shapely Polygon/MultiPolygon/collection to ring arrays."""
    if geom is None or geom.is_empty:
        return []
    if hasattr(geom, "exterior") and hasattr(geom, "interiors"):
        ext = _as_ring(geom.exterior.coords)
        holes = [_as_ring(h.coords) for h in geom.interiors]
        return [(ext, holes)]
    if hasattr(geom, "geoms"):
        out: list[PolygonSpec] = []
        for part in geom.geoms:
            out.extend(_polygon_specs_from_shapely(part))
        return out
    return []


def _normalize_spec(item: Any) -> PolygonSpec:
    """Accept (exterior, holes), a bare exterior ring, or a shapely polygon."""
    if hasattr(item, "exterior") or hasattr(item, "geoms"):
        specs = _polygon_specs_from_shapely(item)
        if len(specs) != 1:
            raise ValueError("expected a single polygon")
        return specs[0]
    if isinstance(item, np.ndarray) and item.ndim == 2:
        return (_as_ring(item), [])
    if isinstance(item, (tuple, list)):
        if len(item) == 2 and isinstance(item[1], (list, tuple)):
            exterior = _as_ring(item[0])
            holes = [_as_ring(h) for h in item[1]]
            if all(h.ndim == 2 for h in holes):
                return (exterior, holes)
        # A bare ring passed as a nested coordinate list.
        return (_as_ring(item), [])
    raise TypeError(f"unsupported polygon specification: {type(item)!r}")


def _normalize_planar_polygons(polygons: Any) -> list[PolygonSpec]:
    if hasattr(polygons, "exterior") or hasattr(polygons, "geoms"):
        specs = _polygon_specs_from_shapely(polygons)
        if not specs:
            raise ValueError("water domain contains no polygon area")
        return specs
    specs = [_normalize_spec(item) for item in polygons]
    if not specs:
        raise ValueError("water domain contains no polygons")
    return specs


def _bbox_of_specs(specs: list[PolygonSpec]) -> Bounds:
    all_pts = np.vstack([spec[0] for spec in specs])
    return (
        float(np.min(all_pts[:, 0])),
        float(np.min(all_pts[:, 1])),
        float(np.max(all_pts[:, 0])),
        float(np.max(all_pts[:, 1])),
    )


def _fill_nonfinite(values: np.ndarray, ny: int, nx: int) -> np.ndarray | None:
    """Nearest-neighbour-like fill for scattered NaNs via iterative neighbour averaging."""
    grid = values.reshape(ny, nx).astype(np.float64, copy=True)
    finite = np.isfinite(grid)
    if not finite.any():
        return None
    if finite.all():
        return grid.ravel()
    fallback = float(np.nanmean(grid))
    for _ in range(max(ny, nx) + 2):
        missing = ~np.isfinite(grid)
        if not missing.any():
            break
        padded = np.pad(grid, 1, mode="constant", constant_values=np.nan)
        stack = np.stack(
            [
                padded[:-2, 1:-1],
                padded[2:, 1:-1],
                padded[1:-1, :-2],
                padded[1:-1, 2:],
                padded[:-2, :-2],
                padded[:-2, 2:],
                padded[2:, :-2],
                padded[2:, 2:],
            ],
            axis=0,
        )
        count = np.sum(np.isfinite(stack), axis=0)
        total = np.nansum(stack, axis=0)
        fill_mask = missing & (count > 0)
        if not fill_mask.any():
            break
        grid[fill_mask] = total[fill_mask] / count[fill_mask]
    grid[~np.isfinite(grid)] = fallback
    return grid.ravel()


def _sample_bilinear(
    elevation: np.ndarray,
    bounds: Bounds,
    x: np.ndarray,
    y: np.ndarray,
    fill: float,
    pixel_centers: bool,
) -> np.ndarray:
    west, south, east, north = bounds
    if east <= west or north <= south:
        return np.full(x.shape, fill, dtype=np.float64)
    ny, nx = elevation.shape
    if pixel_centers:
        dx = (east - west) / nx
        dy = (north - south) / ny
        col = (x - west) / dx - 0.5
        row = (north - y) / dy - 0.5
    else:
        col = (x - west) / (east - west) * (nx - 1)
        row = (north - y) / (north - south) * (ny - 1)
    col = np.clip(col, 0.0, nx - 1.0)
    row = np.clip(row, 0.0, ny - 1.0)
    c0 = np.floor(col).astype(np.int64)
    r0 = np.floor(row).astype(np.int64)
    c1 = np.minimum(c0 + 1, nx - 1)
    r1 = np.minimum(r0 + 1, ny - 1)
    tx = col - c0
    ty = row - r0
    v00 = elevation[r0, c0]
    v10 = elevation[r0, c1]
    v01 = elevation[r1, c0]
    v11 = elevation[r1, c1]
    w00 = (1.0 - tx) * (1.0 - ty)
    w10 = tx * (1.0 - ty)
    w01 = (1.0 - tx) * ty
    w11 = tx * ty
    num = (
        np.where(np.isfinite(v00), v00 * w00, 0.0)
        + np.where(np.isfinite(v10), v10 * w10, 0.0)
        + np.where(np.isfinite(v01), v01 * w01, 0.0)
        + np.where(np.isfinite(v11), v11 * w11, 0.0)
    )
    den = (
        np.where(np.isfinite(v00), w00, 0.0)
        + np.where(np.isfinite(v10), w10, 0.0)
        + np.where(np.isfinite(v01), w01, 0.0)
        + np.where(np.isfinite(v11), w11, 0.0)
    )
    out = np.full(x.shape, fill, dtype=np.float64)
    good = den > 0.0
    out[good] = num[good] / den[good]
    return out


def _is_numeric_point(value: Any) -> bool:
    return (
        isinstance(value, (list, tuple, np.ndarray))
        and len(value) == 2
        and all(isinstance(v, (int, float, np.number)) and not isinstance(v, bool) for v in value)
    )


def _normalize_open_boundaries(
    open_boundaries: Any | None,
) -> list[tuple[np.ndarray, str | None, Any]]:
    """Normalize open boundaries to ``(polyline, label, crs)`` triples.

    Accepts a list of polylines, :class:`OpenBoundary` objects, GeoJSON
    Feature/LineString dicts, Shapely geometries, and ``(geometry, label)``
    tuples.
    """
    if open_boundaries is None:
        return []

    def _needs_single(value: Any) -> bool:
        if isinstance(value, (OpenBoundary, str, bytes, dict)) or hasattr(value, "geom_type"):
            return True
        if isinstance(value, np.ndarray):
            return value.ndim == 2
        return bool(isinstance(value, tuple) and len(value) == 2 and isinstance(value[1], str))

    if _needs_single(open_boundaries):
        items: list[Any] = [open_boundaries]
    elif isinstance(open_boundaries, (list, tuple)):
        seq = list(open_boundaries)
        if not seq:
            return []
        items = [seq] if all(_is_numeric_point(v) for v in seq) else seq
    else:
        items = list(open_boundaries)

    out: list[tuple[np.ndarray, str | None, Any]] = []
    for item in items:
        label: Any = None
        crs: Any = None
        if isinstance(item, OpenBoundary):
            label = item.label
            crs = item.crs
            lines = _geojson_constraint_lines(item.geometry)
        elif isinstance(item, dict):
            crs = item.get("crs")
            raw_props = item.get("properties")
            props: dict[Any, Any] = raw_props if isinstance(raw_props, dict) else {}
            label = item.get("label", item.get("name", props.get("label", props.get("name"))))
            geom = item.get("geometry", item)
            lines = _geojson_constraint_lines(geom)
        elif (
            isinstance(item, tuple)
            and len(item) == 2
            and (isinstance(item[1], str) or item[1] is None)
            and not _is_numeric_point(item[0])
        ):
            lines = _geojson_constraint_lines(item[0])
            label = item[1]
        else:
            lines = _geojson_constraint_lines(item)
        for line in lines:
            out.append((line, None if label is None else str(label), crs))
    return out


class GeoData:
    """Planar water domain plus optional source bathymetry.

    Coordinates stored on the instance are projected metres. When constructed
    from geographic files, a local stereographic projection (or user-supplied
    CRS) is used, with pyproj transformers retained for lon/lat conversion.
    """

    def __init__(
        self,
        polygons_m: list[PolygonSpec],
        open_boundaries_m: list[np.ndarray],
        *,
        projection: str | None = None,
        bbox_lonlat: Bounds | None = None,
        elevation: np.ndarray | None = None,
        elevation_bounds: Bounds | None = None,
        to_metric: Any = None,
        to_lonlat: Any = None,
        elevation_pixel_centers: bool = True,
        contour_level: float | None = None,
        raster_resolution_deg: float | None = None,
        constraints_m: list[tuple[np.ndarray, str]] | None = None,
        open_boundary_labels: list[str | None] | None = None,
        elevation_windows: list[Any] | None = None,
        raster_windows: list[dict[str, Any]] | None = None,
    ) -> None:
        if not polygons_m:
            raise ValueError("water domain requires at least one polygon")
        self.polygons_m = polygons_m
        self.open_boundaries_m = [
            np.ascontiguousarray(line, dtype=np.float64) for line in open_boundaries_m
        ]
        label_list = list(open_boundary_labels) if open_boundary_labels is not None else []
        if len(label_list) < len(self.open_boundaries_m):
            label_list.extend([None] * (len(self.open_boundaries_m) - len(label_list)))
        self.open_boundary_labels: list[str | None] = [
            None if label is None else str(label)
            for label in label_list[: len(self.open_boundaries_m)]
        ]
        self.bbox_m = _bbox_of_specs(polygons_m)
        self.projection = projection
        self.bbox_lonlat = bbox_lonlat
        self._elevation = elevation
        self._elevation_bounds = elevation_bounds
        self._elevation_pixel_centers = elevation_pixel_centers
        self._elevation_windows = list(elevation_windows or [])
        self.raster_windows = list(raster_windows or [])
        self._to_metric = to_metric
        self._to_lonlat = to_lonlat
        self.contour_level = contour_level
        self.raster_resolution_deg = raster_resolution_deg
        self.constraints_m: list[tuple[np.ndarray, str]] = []
        for item in constraints_m or []:
            if isinstance(item, ConstraintLine):
                line, tag = item.points, item.tag
            else:
                line, tag = item[0], item[1]
            self.constraints_m.append((_as_constraint_line(line), str(tag or "constraint")))

    @property
    def bounds(self) -> Bounds:
        return self.bbox_m

    @property
    def has_elevation(self) -> bool:
        return self._elevation is not None

    @property
    def land_or_water_rings(self) -> list[np.ndarray]:
        rings: list[np.ndarray] = []
        for ext, holes in self.polygons_m:
            rings.append(ext)
            rings.extend(holes)
        return rings

    @property
    def polygons_flat(self) -> list[tuple[list[float], list[list[float]]]]:
        return [
            (ext.ravel().tolist(), [hole.ravel().tolist() for hole in holes])
            for ext, holes in self.polygons_m
        ]

    @property
    def open_boundaries_flat(self) -> list[list[float]]:
        return [line.ravel().tolist() for line in self.open_boundaries_m]

    @property
    def open_boundaries_named(self) -> list[OpenBoundary]:
        """Copy of open boundaries as :class:`OpenBoundary` items with labels."""
        return [
            OpenBoundary(geometry=line.copy(), label=label)
            for line, label in zip(self.open_boundaries_m, self.open_boundary_labels, strict=True)
        ]

    @property
    def constraints(self) -> list[ConstraintLine]:
        return [ConstraintLine(points=line.copy(), tag=tag) for line, tag in self.constraints_m]

    @property
    def constraints_flat(self) -> list[tuple[list[float], str]]:
        return [(line.ravel().tolist(), tag) for line, tag in self.constraints_m]

    def to_metric(self, points_lonlat: Any) -> np.ndarray:
        pts = np.asarray(points_lonlat, dtype=np.float64)
        if self._to_metric is None:
            return pts
        if pts.ndim == 1:
            x, y = self._to_metric.transform(float(pts[0]), float(pts[1]))
            return np.array([x, y], dtype=np.float64)
        flat = pts.reshape(-1, 2)
        if len(flat) == 1:
            x, y = self._to_metric.transform(float(flat[0, 0]), float(flat[0, 1]))
            return np.array([[x, y]], dtype=np.float64)
        x, y = self._to_metric.transform(flat[:, 0], flat[:, 1])
        return np.column_stack([x, y])

    def to_lonlat(self, points_m: Any) -> np.ndarray:
        pts = np.asarray(points_m, dtype=np.float64)
        if self._to_lonlat is None:
            return pts
        if pts.ndim == 1:
            x, y = self._to_lonlat.transform(float(pts[0]), float(pts[1]))
            return np.array([x, y], dtype=np.float64)
        flat = pts.reshape(-1, 2)
        if len(flat) == 1:
            x, y = self._to_lonlat.transform(float(flat[0, 0]), float(flat[0, 1]))
            return np.array([[x, y]], dtype=np.float64)
        x, y = self._to_lonlat.transform(flat[:, 0], flat[:, 1])
        return np.column_stack([x, y])

    def _has_geographic_projection(self) -> bool:
        return self._to_lonlat is not None and self.bbox_lonlat is not None

    def projection_scale_factor(self, points_m: Any) -> Any:
        """Local projection scale factor ``k = projected_length / geodesic_length``.

        For geographic/projected domains (built with :meth:`from_files`), this
        evaluates the ellipsoidal map scale using ``pyproj.Geod`` finite
        differences on the inverse projection. Planar domains without a
        geographic CRS return ``1.0``.
        """
        pts = np.asarray(points_m, dtype=np.float64)
        single = pts.ndim == 1
        flat = pts.reshape(-1, 2)
        if not self._has_geographic_projection():
            vals = np.ones(len(flat), dtype=np.float64)
        else:
            try:
                from pyproj import Geod
            except ImportError as exc:  # pragma: no cover
                raise ImportError(
                    "pyproj is required for projection_scale_factor(); install oceanmesh-rs[geo]"
                ) from exc
            eps = 10.0  # metres; scale factor varies slowly over a 20 m stencil
            geod = Geod(ellps="WGS84")
            xs = flat[:, 0]
            ys = flat[:, 1]
            lon_m, lat_m = self._to_lonlat.transform(xs - eps, ys)
            lon_p, lat_p = self._to_lonlat.transform(xs + eps, ys)
            _, _, dx = geod.inv(lon_m, lat_m, lon_p, lat_p)
            lon_m, lat_m = self._to_lonlat.transform(xs, ys - eps)
            lon_p, lat_p = self._to_lonlat.transform(xs, ys + eps)
            _, _, dy = geod.inv(lon_m, lat_m, lon_p, lat_p)
            kx = (2.0 * eps) / np.maximum(np.abs(np.asarray(dx, dtype=np.float64)), 1e-12)
            ky = (2.0 * eps) / np.maximum(np.abs(np.asarray(dy, dtype=np.float64)), 1e-12)
            vals = np.sqrt(kx * ky)
            vals = np.where(np.isfinite(vals) & (vals > 0.0), vals, 1.0)
        return float(vals[0]) if single else vals

    def scale_factor_grid(self, grid: _core.SizeGrid) -> _core.SizeGrid:
        """Return a ``SizeGrid`` of local projection scale factors on ``grid``."""
        xs = np.asarray(grid.x(), dtype=np.float64)
        ys = np.asarray(grid.y(), dtype=np.float64)
        if not self._has_geographic_projection():
            values = np.ones(len(xs) * len(ys), dtype=np.float64)
        else:
            xx, yy = np.meshgrid(xs, ys)
            pts = np.column_stack([xx.ravel(), yy.ravel()])
            values = np.asarray(self.projection_scale_factor(pts), dtype=np.float64).reshape(-1)
        return _core.SizeGrid(xs.tolist(), ys.tolist(), values.tolist())

    def sample_elevation(self, points_m: Any, fill: float = np.nan) -> np.ndarray:
        """Sample bed elevation (positive up, metres) at projected points."""
        pts = np.asarray(points_m, dtype=np.float64)
        single = pts.ndim == 1
        flat = pts.reshape(-1, 2)
        if self._elevation is None or self._elevation_bounds is None:
            out = np.full(len(flat), fill, dtype=np.float64)
            return out[0] if single else out
        source = flat if self._to_lonlat is None else self.to_lonlat(flat)
        if self._elevation_windows:
            vals = np.full(len(flat), fill, dtype=np.float64)
            remaining = np.ones(len(flat), dtype=bool)
            for mosaic in self._elevation_windows:
                if not remaining.any():
                    break
                idx = np.flatnonzero(remaining)
                west, south, east, north = mosaic.bounds
                inside = (
                    (source[idx, 0] >= west)
                    & (source[idx, 0] <= east)
                    & (source[idx, 1] >= south)
                    & (source[idx, 1] <= north)
                )
                if not inside.any():
                    continue
                sub = idx[inside]
                sampled = _sample_bilinear(
                    mosaic.values,
                    mosaic.bounds,
                    source[sub, 0],
                    source[sub, 1],
                    fill,
                    True,
                )
                finite = np.isfinite(sampled)
                vals[sub[finite]] = sampled[finite]
                remaining[sub[finite]] = False
            if remaining.any():
                idx = np.flatnonzero(remaining)
                vals[idx] = _sample_bilinear(
                    self._elevation,
                    self._elevation_bounds,
                    source[idx, 0],
                    source[idx, 1],
                    fill,
                    self._elevation_pixel_centers,
                )
            return vals[0] if single else vals
        vals = _sample_bilinear(
            self._elevation,
            self._elevation_bounds,
            source[:, 0],
            source[:, 1],
            fill,
            self._elevation_pixel_centers,
        )
        return vals[0] if single else vals

    def elevation_grid(self, grid: _core.SizeGrid) -> np.ndarray | None:
        """Resample source bed elevation onto a Rust SizeGrid (row-major)."""
        if self._elevation is None:
            return None
        xs = np.asarray(grid.x(), dtype=np.float64)
        ys = np.asarray(grid.y(), dtype=np.float64)
        xx, yy = np.meshgrid(xs, ys)
        vals = self.sample_elevation(np.column_stack([xx.ravel(), yy.ravel()]), fill=np.nan)
        return _fill_nonfinite(vals, len(ys), len(xs))

    @classmethod
    def from_planar(
        cls,
        polygons: Any,
        open_boundaries: list[Any] | None = None,
        *,
        elevation: Any = None,
        elevation_bounds: Bounds | None = None,
        depth_positive_down: bool = False,
        projection: str | None = None,
        constraints: Any | None = None,
    ) -> GeoData:
        """Create a planar (metre-coordinate) domain for tests and local studies."""
        specs = _normalize_planar_polygons(polygons)
        raw_open = _normalize_open_boundaries(open_boundaries)
        lines: list[np.ndarray] = []
        open_labels: list[str | None] = []
        for line, label, line_crs in raw_open:
            if line_crs is not None:
                if projection is None:
                    raise ValueError(
                        "open boundary with a CRS requires GeoData.from_planar(projection=...)"
                    )
                line = _reproject_constraint_line(line, line_crs, projection)
            lines.append(np.ascontiguousarray(line, dtype=np.float64).reshape(-1, 2))
            open_labels.append(label)
        raw_constraints = _normalize_constraints(constraints)
        constraint_lines: list[tuple[np.ndarray, str]] = []
        for line, tag, line_crs in raw_constraints:
            if line_crs is None:
                constraint_lines.append((line, tag))
            else:
                if projection is None:
                    raise ValueError(
                        "constraint with a CRS requires GeoData.from_planar(projection=...)"
                    )
                constraint_lines.append(
                    (_reproject_constraint_line(line, line_crs, projection), tag)
                )
        elev = None if elevation is None else np.asarray(elevation, dtype=np.float64)
        if elev is not None and depth_positive_down:
            elev = -elev
        bounds = elevation_bounds
        if elev is not None and bounds is None:
            bounds = _bbox_of_specs(specs)
        return cls(
            specs,
            lines,
            projection=projection,
            elevation=elev,
            elevation_bounds=bounds,
            elevation_pixel_centers=False,
            constraints_m=constraint_lines,
            open_boundary_labels=open_labels,
        )

    @classmethod
    def from_arrays(cls, *args: Any, **kwargs: Any) -> GeoData:
        """Alias for :meth:`from_planar`."""
        return cls.from_planar(*args, **kwargs)

    @classmethod
    def from_files(
        cls,
        bbox: tuple[float, float, float, float],
        land_path: Any = None,
        bathy_path: Any = None,
        *,
        topo_path: Any = None,
        contour_level: float | None = None,
        topo_positive_down: bool = False,
        topo_scale: float = 1.0,
        topo_offset: float = 0.0,
        raster_resolution: float | None = None,
        raster_windows: Any | None = None,
        max_raster_pixels: int = 4_000_000,
        blend_level: float = 0.0,
        blend_half_width: float = 2.0,
        contour_min_area: float = 0.0,
        open_boundaries: list[Any] | None = None,
        constraints: Any | None = None,
        projection: str | None = None,
        depth_positive_down: bool = False,
        simplify_tolerance: float = 0.0,
        bathy_band: int = 1,
        bathy_scale: float = 1.0,
        bathy_offset: float = 0.0,
        pinch_buffer: float = 1e-7,
    ) -> GeoData:
        """Build a coastal domain from land polygons and/or geospatial rasters.

        Parameters
        ----------
        bbox:
            Geographic bounding box ``(lon_min, lat_min, lon_max, lat_max)``.
        land_path:
            Optional vector file readable by pyogrio/geopandas containing land
            polygons (e.g. a GSHHG land layer clipped to the region). Not used
            when ``contour_level`` defines the domain.
        bathy_path:
            Offshore bathymetry/elevation raster source: a GeoTIFF, a VRT, a
            glob/directory of tiles, or a list of tile paths (GEBCO, SRTM15+,
            BATNAS, ...). Elevation is positive up unless
            ``depth_positive_down=True``.
        topo_path:
            Optional high-resolution topographic/topobathy raster source
            (e.g. DEMNAS tiles/VRT). Accepts the same source types as
            ``bathy_path`` and is read windowed with overview decimation.
        contour_level:
            If set, extract the water/inundation domain as the region with
            blended elevation ``<= contour_level`` (for example ``0.0`` for a
            port/breakwater shoreline or ``+10.0`` for an overland
            wetting/drying mesh). Replaces land-polygon domain construction.
        topo_positive_down, topo_scale, topo_offset:
            Sign/scale adjustments for ``topo_path``.
        raster_resolution:
            Optional target raster grid spacing in degrees. When omitted, a
            grid bounded by ``max_raster_pixels`` is chosen automatically,
            never finer than the finest input source.
        raster_windows:
            Optional finer local working windows (list of dicts with
            ``bbox``, ``resolution``, and optional ``topo_path``/``bathy_path``
            overrides, or ``(bbox, resolution)`` tuples). Each window is read
            and blended independently within ``max_raster_pixels``; contours
            and node sampling use the finest window covering a point while the
            regional background stays coarse.
        max_raster_pixels:
            Memory guard for the decimated mosaic (default 4 million pixels).
        blend_level, blend_half_width:
            Smoothstep topobathy blend around ``blend_level`` metres elevation
            (topographic data dominates above, bathymetry below).
        contour_min_area:
            Drop contour polygons smaller than this lon/lat area (degrees²).
        open_boundaries:
            Optional explicit open-boundary polylines with optional labels
            (``OpenBoundary``, dict with ``geometry``/``label``/``crs``,
            ``(geometry, label)`` tuples, GeoJSON, Shapely, or coordinate
            arrays). Coordinates default to WGS84 lon/lat; by default,
            water-domain segments on the bounding-box edges are used.
        constraints:
            Optional internal hard-constraint polylines in lon/lat (NumPy
            arrays, Shapely LineStrings, GeoJSON, or dicts/ConstraintLine with
            an optional ``tag``/``group``).
        projection:
            Optional pyproj CRS string. Defaults to a local stereographic CRS
            centred on ``bbox``.
        """
        try:
            import shapely
            from pyproj import CRS, Transformer
            from shapely.geometry import LineString, MultiLineString, Polygon, box
            from shapely.ops import unary_union
        except ImportError as exc:  # pragma: no cover - exercised via extras install
            raise ImportError(
                "GeoData.from_files requires the 'geo' extra: pip install 'oceanmesh-rs[geo]'"
            ) from exc

        lon_min, lat_min, lon_max, lat_max = (float(v) for v in bbox)
        if not (lon_min < lon_max and lat_min < lat_max):
            raise ValueError("bbox must be (lon_min, lat_min, lon_max, lat_max)")
        constraint_lonlat = _normalize_constraints(constraints)
        raw_open = _normalize_open_boundaries(open_boundaries)
        bbox_poly = box(lon_min, lat_min, lon_max, lat_max)
        bbox_f = (lon_min, lat_min, lon_max, lat_max)

        has_bathy = bathy_path is not None
        has_topo = topo_path is not None
        if contour_level is not None and not (has_bathy or has_topo):
            raise ValueError("contour_level requires topo_path and/or bathy_path raster")

        def _build_mosaic(
            topo_src: Any,
            bathy_src: Any,
            bounds: tuple[float, float, float, float],
            resolution: float,
        ) -> Any:
            bathy_mosaic = (
                read_raster_mosaic(
                    bathy_src,
                    bounds,
                    target_resolution=resolution,
                    max_pixels=max_raster_pixels,
                    band=bathy_band,
                    positive_down=depth_positive_down,
                    scale=bathy_scale,
                    offset=bathy_offset,
                    resampling="bilinear",
                )
                if bathy_src is not None
                else None
            )
            topo_mosaic = (
                read_raster_mosaic(
                    topo_src,
                    bounds,
                    target_resolution=resolution,
                    max_pixels=max_raster_pixels,
                    band=1,
                    positive_down=topo_positive_down,
                    scale=topo_scale,
                    offset=topo_offset,
                    resampling="average",
                )
                if topo_src is not None
                else None
            )
            if topo_mosaic is not None and bathy_mosaic is not None:
                return blend_topobathy(
                    topo_mosaic,
                    bathy_mosaic,
                    blend_level=blend_level,
                    blend_half_width=blend_half_width,
                )
            return topo_mosaic if topo_mosaic is not None else bathy_mosaic

        window_specs: list[dict[str, Any]] = []
        if raster_windows is not None:
            single_window_tuple = (
                isinstance(raster_windows, tuple)
                and len(raster_windows) == 2
                and not isinstance(raster_windows[1], bool)
                and isinstance(raster_windows[1], (int, float))
                and isinstance(raster_windows[0], (list, tuple, np.ndarray))
            )
            if isinstance(raster_windows, dict):
                raw_windows: list[Any] = [raster_windows]
            elif single_window_tuple:
                raw_windows = [raster_windows]
            else:
                raw_windows = list(raster_windows)
            for wi, item in enumerate(raw_windows):
                if isinstance(item, dict):
                    allowed_keys = {
                        "bbox",
                        "resolution",
                        "topo_path",
                        "bathy_path",
                        "simplify_tolerance",
                    }
                    extra = set(item) - allowed_keys
                    if extra:
                        raise ValueError(f"unknown raster window keys: {sorted(extra)}")
                    if "bbox" not in item or "resolution" not in item:
                        raise ValueError("raster window dict requires 'bbox' and 'resolution'")
                    wb = tuple(float(v) for v in item["bbox"])
                    wres = float(item["resolution"])
                    wtopo = item.get("topo_path", topo_path)
                    wbathy = item.get("bathy_path", bathy_path)
                    wsimplify = item.get("simplify_tolerance")
                else:
                    try:
                        wb_raw, wres_raw = item
                    except (TypeError, ValueError) as exc:
                        raise ValueError(
                            "raster window must be {'bbox','resolution',...} or (bbox, resolution)"
                        ) from exc
                    wb = tuple(float(v) for v in wb_raw)
                    wres = float(wres_raw)
                    wtopo = topo_path
                    wbathy = bathy_path
                    wsimplify = None
                if len(wb) != 4:
                    raise ValueError("raster window bbox must have 4 numbers")
                wb = (
                    max(lon_min, min(wb[0], wb[2])),
                    max(lat_min, min(wb[1], wb[3])),
                    min(lon_max, max(wb[0], wb[2])),
                    min(lat_max, max(wb[1], wb[3])),
                )
                if wb[2] <= wb[0] or wb[3] <= wb[1]:
                    raise ValueError(f"raster window {wi} lies outside the domain bbox")
                if not np.isfinite(wres) or wres <= 0.0:
                    raise ValueError("raster window resolution must be positive and finite")
                if wsimplify is not None:
                    wsimplify = float(wsimplify)
                    if not np.isfinite(wsimplify) or wsimplify < 0.0:
                        raise ValueError(
                            "raster window simplify_tolerance must be non-negative and finite"
                        )
                if wtopo is None and wbathy is None:
                    raise ValueError("raster window requires topo_path and/or bathy_path")
                window_specs.append(
                    {
                        "bbox": wb,
                        "resolution": wres,
                        "topo_path": wtopo,
                        "bathy_path": wbathy,
                        "simplify_tolerance": wsimplify,
                    }
                )

        mosaic = None
        grid_resolution: float | None = None
        if has_bathy or has_topo:
            if raster_resolution is None:
                all_sources: list[Any] = []
                if has_bathy:
                    all_sources.extend(normalize_raster_sources(bathy_path))
                if has_topo:
                    all_sources.extend(normalize_raster_sources(topo_path))
                min_source_res = source_min_resolution_deg(all_sources)
                auto_res = float(
                    np.sqrt((lon_max - lon_min) * (lat_max - lat_min) / float(max_raster_pixels))
                )
                grid_resolution = max(auto_res, min_source_res)
            else:
                grid_resolution = float(raster_resolution)
                if not np.isfinite(grid_resolution) or grid_resolution <= 0.0:
                    raise ValueError("raster_resolution must be positive and finite")
            mosaic = _build_mosaic(topo_path, bathy_path, bbox_f, grid_resolution)

        elevation_windows: list[Any] = []
        window_tolerances: list[float | None] = []
        raster_window_meta: list[dict[str, Any]] = []
        for spec in window_specs:
            if spec["topo_path"] is None and spec["bathy_path"] is None:
                continue
            win_mosaic = _build_mosaic(
                spec["topo_path"],
                spec["bathy_path"],
                spec["bbox"],
                spec["resolution"],
            )
            if win_mosaic is None:
                continue
            elevation_windows.append(win_mosaic)
            window_tolerances.append(spec["simplify_tolerance"])
            raster_window_meta.append(
                {
                    "bbox": list(spec["bbox"]),
                    "resolution": float(spec["resolution"]),
                    "sources": list(win_mosaic.sources),
                    "simplify_tolerance": spec["simplify_tolerance"],
                }
            )
        window_order = sorted(
            range(len(elevation_windows)),
            key=lambda i: abs(float(elevation_windows[i].resolution[0])),
        )
        elevation_windows = [elevation_windows[i] for i in window_order]
        window_tolerances = [window_tolerances[i] for i in window_order]

        if contour_level is not None:
            assert mosaic is not None
            water = contour_water_geometry(
                mosaic,
                float(contour_level),
                bbox_f,
                simplify_tolerance=simplify_tolerance,
                min_area=contour_min_area,
            )
            # Replace the coarse contour inside each fine window with the
            # window's own higher-resolution contour (coarsest first so finer
            # overlapping windows win).
            for win, wtol in reversed(list(zip(elevation_windows, window_tolerances, strict=True))):
                wb = win.bounds
                win_poly = box(*wb)
                tol = simplify_tolerance if wtol is None else float(wtol)
                try:
                    fine_water = contour_water_geometry(
                        win,
                        float(contour_level),
                        wb,
                        simplify_tolerance=tol,
                        min_area=contour_min_area,
                    )
                except ValueError:
                    fine_water = Polygon()
                outside = water.difference(win_poly)
                water = shapely.make_valid(unary_union([outside, fine_water]))
        else:
            water = bbox_poly
            if land_path is not None:
                try:
                    import pyogrio
                except ImportError as exc:  # pragma: no cover
                    raise ImportError(
                        "land polygon input requires pyogrio: pip install 'oceanmesh-rs[geo]'"
                    ) from exc
                gdf = pyogrio.read_dataframe(str(land_path), bbox=bbox)
                if len(gdf) > 0:
                    geoms = shapely.make_valid(gdf.geometry.values)
                    clipped = [shapely.intersection(g, bbox_poly) for g in geoms]
                    land = unary_union([g for g in clipped if not g.is_empty])
                    if pinch_buffer > 0.0 and not land.is_empty:
                        # Expand land by a tiny amount (default ~1 cm) so islands
                        # that touch the bbox or each other at a single vertex carve
                        # a clean notch instead of a pinched water boundary.
                        land = land.buffer(pinch_buffer, join_style=2)
                    water = bbox_poly.difference(land)
            if simplify_tolerance > 0.0:
                water = water.simplify(simplify_tolerance, preserve_topology=True)
            water = shapely.make_valid(water)
        lonlat_specs = _polygon_specs_from_shapely(water)
        if not lonlat_specs:
            raise ValueError("domain geometry is empty for the requested bbox")

        if projection is None:
            lat0 = 0.5 * (lat_min + lat_max)
            lon0 = 0.5 * (lon_min + lon_max)
            proj_crs = CRS.from_proj4(
                f"+proj=stere +lat_0={lat0} +lon_0={lon0} +k=1 +x_0=0 +y_0=0 "
                "+datum=WGS84 +units=m +no_defs"
            )
        else:
            proj_crs = CRS.from_user_input(projection)
        to_metric = Transformer.from_crs("EPSG:4326", proj_crs, always_xy=True)
        to_lonlat = Transformer.from_crs(proj_crs, "EPSG:4326", always_xy=True)

        def transform_ring(arr: np.ndarray) -> np.ndarray:
            x, y = to_metric.transform(arr[:, 0], arr[:, 1])
            return np.ascontiguousarray(np.column_stack([x, y]))

        polygons_m: list[PolygonSpec] = [
            (transform_ring(ext), [transform_ring(h) for h in holes]) for ext, holes in lonlat_specs
        ]

        lines_m: list[np.ndarray] = []
        open_labels_m: list[str | None] = []

        def _append_water_boundary_parts(geom_part: Any, label: str | None) -> int:
            parts: list[Any] = []
            if isinstance(geom_part, LineString):
                parts = [geom_part]
            elif isinstance(geom_part, MultiLineString):
                parts = list(geom_part.geoms)
            elif hasattr(geom_part, "geoms"):
                parts = [g for g in geom_part.geoms if isinstance(g, LineString)]
            added = 0
            for part in parts:
                coords = np.asarray(part.coords, dtype=np.float64)[:, :2]
                if len(coords) >= 2:
                    lines_m.append(transform_ring(coords))
                    open_labels_m.append(label)
                    added += 1
            return added

        if open_boundaries is not None:
            boundary_geom = water.boundary
            for line, label, line_crs in raw_open:
                arr = np.asarray(line, dtype=np.float64).reshape(-1, 2)
                if len(arr) < 2:
                    continue
                if line_crs is None or _is_wgs84_crs(line_crs):
                    arr_ll = arr
                else:
                    arr_ll = _reproject_constraint_line(arr, line_crs, "EPSG:4326")
                added = 0
                try:
                    inter = boundary_geom.intersection(LineString(arr_ll))
                    added = _append_water_boundary_parts(inter, label)
                except Exception:  # pragma: no cover - shapely topology fallback
                    added = 0
                if added == 0:
                    # Keep the explicit line if it does not sit exactly on the
                    # domain boundary (caller may intersect it another way).
                    lines_m.append(transform_ring(arr_ll))
                    open_labels_m.append(label)
        else:
            boundaries = water.boundary
            sides = [
                LineString([(lon_min, lat_min), (lon_max, lat_min)]),
                LineString([(lon_max, lat_min), (lon_max, lat_max)]),
                LineString([(lon_max, lat_max), (lon_min, lat_max)]),
                LineString([(lon_min, lat_max), (lon_min, lat_min)]),
            ]
            for side in sides:
                inter = boundaries.intersection(side)
                parts: list[Any] = []
                if isinstance(inter, LineString):
                    parts = [inter]
                elif isinstance(inter, MultiLineString):
                    parts = list(inter.geoms)
                elif hasattr(inter, "geoms"):
                    parts = [g for g in inter.geoms if isinstance(g, LineString)]
                for part in parts:
                    coords = np.asarray(part.coords, dtype=np.float64)[:, :2]
                    if len(coords) >= 2:
                        lines_m.append(transform_ring(coords))
                        open_labels_m.append(None)

        constraints_m: list[tuple[np.ndarray, str]] = []
        for line, tag, line_crs in constraint_lonlat:
            if line_crs is None or _is_wgs84_crs(line_crs):
                constraints_m.append((transform_ring(line), tag))
            else:
                transformed = _reproject_constraint_line(line, line_crs, proj_crs)
                constraints_m.append((transformed, tag))

        elevation = None if mosaic is None else mosaic.values
        elevation_bounds = None if mosaic is None else mosaic.bounds
        return cls(
            polygons_m,
            lines_m,
            projection=proj_crs.to_string(),
            bbox_lonlat=(lon_min, lat_min, lon_max, lat_max),
            elevation=elevation,
            elevation_bounds=elevation_bounds,
            to_metric=to_metric,
            to_lonlat=to_lonlat,
            contour_level=contour_level,
            raster_resolution_deg=grid_resolution,
            constraints_m=constraints_m,
            open_boundary_labels=open_labels_m,
            elevation_windows=elevation_windows,
            raster_windows=raster_window_meta,
        )
