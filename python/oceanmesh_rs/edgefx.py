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
    crs: Any | None = None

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


def _refinement_arrays(polygons, polylines) -> list[np.ndarray]:
    arrays: list[np.ndarray] = [ext.reshape(-1, 2) for ext, _ in polygons]
    for _, holes in polygons:
        arrays.extend(h.reshape(-1, 2) for h in holes)
    arrays.extend(line.reshape(-1, 2) for line in polylines)
    return arrays


def _looks_lonlat_for(geodata: GeoData | None, arrays: list[np.ndarray]) -> bool:
    if geodata is None or not geodata._has_geographic_projection():
        return False
    if geodata.bbox_lonlat is None or geodata.projection is None:
        return False
    pts = np.vstack(arrays)
    if pts[:, 0].min() < -180.0 or pts[:, 0].max() > 180.0:
        return False
    if pts[:, 1].min() < -90.0 or pts[:, 1].max() > 90.0:
        return False
    lon_min, lat_min, lon_max, lat_max = geodata.bbox_lonlat
    span_lon = max(lon_max - lon_min, 1e-6)
    span_lat = max(lat_max - lat_min, 1e-6)
    margin = 0.5 * max(span_lon, span_lat)
    return (
        pts[:, 0].min() >= lon_min - margin
        and pts[:, 0].max() <= lon_max + margin
        and pts[:, 1].min() >= lat_min - margin
        and pts[:, 1].max() <= lat_max + margin
    )


def _reproject_refinement_arrays(
    polygons,
    polylines,
    source_crs: Any,
    geodata: GeoData,
) -> tuple[list[tuple[np.ndarray, list[np.ndarray]]], list[np.ndarray]]:
    if geodata.projection is None:
        raise ValueError("reprojecting refinement zones requires a GeoData projection")
    try:
        from pyproj import CRS, Transformer
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Reprojecting refinement zones requires pyproj: install oceanmesh-rs[geo]"
        ) from exc
    src = CRS.from_user_input(source_crs)
    dst = CRS.from_user_input(geodata.projection)
    if src == dst:
        return polygons, polylines
    transformer = Transformer.from_crs(src, dst, always_xy=True)

    def transform(arr: np.ndarray) -> np.ndarray:
        x, y = transformer.transform(arr[:, 0], arr[:, 1])
        out = np.ascontiguousarray(np.column_stack([x, y]), dtype=np.float64)
        if not np.isfinite(out).all():
            raise ValueError("refinement geometry reprojection produced non-finite coordinates")
        return out

    new_polys = [(transform(ext), [transform(hole) for hole in holes]) for ext, holes in polygons]
    new_lines = [transform(line) for line in polylines]
    return new_polys, new_lines


def _normalize_refinements(
    refinements: Any | None, geodata: GeoData | None = None
) -> list[dict[str, Any]]:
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
    allowed = {"geometry", "h_target", "buffer", "kind", "tag", "crs"}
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
                crs=item.get("crs"),
            )
        else:
            raise TypeError(f"unsupported refinement specification: {type(item)!r}")
        polygons, polylines = _split_refinement_geometry(zone.geometry, zone.kind)
        if not polygons and not polylines:
            raise ValueError("refinement geometry is empty")
        source_crs = zone.crs
        if source_crs is None and geodata is not None:
            arrays = _refinement_arrays(polygons, polylines)
            if _looks_lonlat_for(geodata, arrays):
                source_crs = "EPSG:4326"
        if source_crs is not None and geodata is not None:
            polygons, polylines = _reproject_refinement_arrays(
                polygons, polylines, source_crs, geodata
            )
        bbox_pts = [ext.reshape(-1, 2) for ext, _ in polygons]
        for _, holes in polygons:
            bbox_pts.extend(h.reshape(-1, 2) for h in holes)
        bbox_pts.extend(line.reshape(-1, 2) for line in polylines)
        stacked = np.vstack(bbox_pts)
        bbox = (
            float(stacked[:, 0].min()),
            float(stacked[:, 1].min()),
            float(stacked[:, 0].max()),
            float(stacked[:, 1].max()),
        )
        normalized.append(
            {
                "zone": zone,
                "bbox": bbox,
                "polygons": [
                    (ext.ravel().tolist(), [hole.ravel().tolist() for hole in holes])
                    for ext, holes in polygons
                ],
                "polylines": [line.ravel().tolist() for line in polylines],
            }
        )
    return normalized


def _normalize_nested_boxes(
    nested_boxes: Any | None,
    default_spacing: float,
    override_spacing: float | None,
) -> list[dict[str, Any]]:
    if nested_boxes is None:
        return []
    if (
        isinstance(nested_boxes, dict)
        or hasattr(nested_boxes, "geom_type")
        or (isinstance(nested_boxes, np.ndarray) and nested_boxes.ndim == 1)
    ):
        items = [nested_boxes]
    elif isinstance(nested_boxes, (list, tuple)):
        if len(nested_boxes) == 0:
            return []
        if len(nested_boxes) == 4 and all(
            isinstance(v, (int, float, np.number)) and not isinstance(v, bool) for v in nested_boxes
        ):
            items = [nested_boxes]
        else:
            items = list(nested_boxes)
    else:
        items = [nested_boxes]
    out: list[dict[str, Any]] = []
    for item in items:
        kind = None
        tag = None
        spacing = None
        if isinstance(item, dict):
            if "geometry" not in item:
                raise ValueError("nested box dict requires 'geometry'")
            allowed = {"geometry", "spacing", "kind", "tag"}
            extra = set(item) - allowed
            if extra:
                raise ValueError(f"unknown nested box keys: {sorted(extra)}")
            geom = item["geometry"]
            spacing = item.get("spacing")
            kind = item.get("kind")
            tag = item.get("tag")
        else:
            geom = item
        if isinstance(geom, (tuple, list, np.ndarray)) and np.asarray(geom).ndim == 1:
            arr = np.asarray(geom, dtype=np.float64)
            if arr.size == 4 and np.isfinite(arr).all():
                x0, y0, x1, y1 = (float(v) for v in arr)
                bbox = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
            else:
                raise ValueError("nested box bbox must contain 4 finite numbers")
        else:
            polys, lines = _split_refinement_geometry(geom, kind)
            if not polys and not lines:
                raise ValueError("nested box geometry is empty")
            pts: list[np.ndarray] = [ext.reshape(-1, 2) for ext, _ in polys]
            for _, holes in polys:
                pts.extend(h.reshape(-1, 2) for h in holes)
            pts.extend(line.reshape(-1, 2) for line in lines)
            stacked = np.vstack(pts)
            bbox = (
                float(stacked[:, 0].min()),
                float(stacked[:, 1].min()),
                float(stacked[:, 0].max()),
                float(stacked[:, 1].max()),
            )
        if spacing is None:
            spacing_value = (
                float(override_spacing) if override_spacing is not None else float(default_spacing)
            )
        else:
            spacing_value = float(spacing)
        if not np.isfinite(spacing_value) or spacing_value <= 0.0:
            raise ValueError("nested box spacing must be positive and finite")
        out.append({"bbox": bbox, "spacing": spacing_value, "tag": tag})
    return out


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
        nested: bool | None = None,
        nested_boxes: Any | None = None,
        nested_spacing: float | None = None,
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
        if nested_spacing is not None:
            nested_spacing = float(nested_spacing)
            if not np.isfinite(nested_spacing) or nested_spacing <= 0.0:
                raise ValueError("nested_spacing must be positive and finite")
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
        self._max_iter = int(max_iter)
        self.dt = None if dt is None else float(dt)
        self.min_cr = float(min_cr)
        self.max_cr = float(max_cr)
        refinement_items = _normalize_refinements(refinements, geodata)
        self.refinements = [item["zone"] for item in refinement_items]
        self._opts: dict[str, Any] = {
            "dis": dis,
            "fs": fs,
            "wl": wl,
            "slp": slp,
            "ch": ch,
            "min_el_ch": min_el_ch,
            "period": period,
            "slope_smooth": slope_smooth,
            "channel_buffer": channel_buffer,
            "channels": channels,
            "feature_grade": feature_grade,
            "sanitize_fill": sanitize_fill,
        }
        min_h_target = min(
            (float(item["zone"].h_target) for item in refinement_items), default=self.h0
        )
        auto_nested = grid_spacing is None and bool(refinement_items) and min_h_target < self.h0
        use_nested = (auto_nested or nested_boxes is not None) if nested is None else bool(nested)
        if use_nested and not refinement_items and nested_boxes is None:
            raise ValueError("nested=True requires refinements or nested_boxes")

        self._components: dict[str, _core.SizeGrid] = {}
        self._patch_meta: list[dict[str, Any]] = []
        self._nested_grid: Any | None = None
        if use_nested:
            base_grid, base_size, base_elev, base_components, base_iters, upper = self._solve_grid(
                geodata.bounds, spacing, [], None
            )
            patch_specs = self._build_patch_specs(
                refinement_items, nested_boxes, nested_spacing, base_grid, upper
            )
            patch_grids: list[_core.SizeGrid] = []
            patch_iters = 0
            for spec in patch_specs:
                pgrid, _, _, _, piters, _ = self._solve_grid(
                    spec["bbox"], spec["spacing"], spec["refinements"], upper
                )
                patch_grids.append(pgrid)
                patch_iters += piters
            nested_obj = _core.NestedSizeGrid(base_grid, patch_grids)
            total_nodes = int(base_grid.nx) * int(base_grid.ny) + sum(
                int(g.nx) * int(g.ny) for g in patch_grids
            )
            limit = self._max_iter if self._max_iter > 0 else max(100_000, total_nodes * 40)
            sync_iters = int(nested_obj.synchronize(float(self.grade), int(limit)))
            self._nested_grid = nested_obj
            self._size_source: Any = nested_obj
            self._grid = base_grid
            self._base_grid = base_size
            self._elev_grid = base_elev
            self._components = base_components
            self._upper = float(upper)
            self.gradient_iterations = base_iters + patch_iters + sync_iters
            self._patch_meta = [
                {
                    "bbox": tuple(float(v) for v in spec["bbox"]),
                    "spacing": float(spec["spacing"]),
                    "kind": spec["kind"],
                    "tag": spec.get("tag"),
                    "n_refinements": len(spec["refinements"]),
                }
                for spec in patch_specs
            ]
            del patch_grids
        else:
            grid, base_size, elev_grid, components, iters, upper = self._solve_grid(
                geodata.bounds, spacing, refinement_items, None
            )
            self._grid = grid
            self._base_grid = base_size
            self._elev_grid = elev_grid
            self._components = components
            self._upper = float(upper)
            self._size_source = grid
            self.gradient_iterations = iters

        self._scale_grid = self.geodata.scale_factor_grid(self._base_grid)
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
            "nested": self._nested_grid is not None,
            "n_patches": len(self._patch_meta),
            "nested_spacing": nested_spacing,
        }
        self._values_cache: np.ndarray | None = None

    def _solve_grid(
        self,
        bounds: tuple[float, float, float, float],
        spacing: float,
        refinement_items: list[dict[str, Any]],
        upper_override: float | None,
    ) -> tuple[_core.SizeGrid, _core.SizeGrid, Any, dict[str, _core.SizeGrid], int, float]:
        opts = self._opts
        local_base = _core.SizeGrid.from_bounds(*bounds, spacing)
        elev_values = self.geodata.elevation_grid(local_base)
        elev_grid: _core.SizeGrid | None = None
        if elev_values is not None:
            elev_grid = _core.SizeGrid(local_base.x(), local_base.y(), elev_values)
        components: dict[str, _core.SizeGrid] = {}
        if opts["dis"] is not None:
            components["dis"] = local_base.shoreline_distance(
                self.geodata.polygons_flat, self.h0, float(opts["dis"]), self.max_el
            )
        if opts["wl"] is not None:
            assert elev_grid is not None
            components["wl"] = local_base.wavelength(
                elev_grid,
                float(opts["wl"]),
                None if opts["period"] is None else float(opts["period"]),
            )
        if opts["slp"] is not None:
            assert elev_grid is not None
            components["slp"] = local_base.slope(
                elev_grid, float(opts["slp"]), int(opts["slope_smooth"])
            )
        if opts["fs"] is not None:
            fg = self.grade if opts["feature_grade"] is None else float(opts["feature_grade"])
            components["fs"] = local_base.feature_size(
                self.geodata.polygons_flat, self.h0, float(opts["fs"]), fg
            )
        if opts["ch"] is not None:
            if opts["channels"] is None:
                raise ValueError("ch requires explicit `channels` polylines")
            assert elev_grid is not None
            flat_lines = [
                np.asarray(line, dtype=np.float64).reshape(-1).tolist() for line in opts["channels"]
            ]
            buffer = (
                float(opts["channel_buffer"])
                if opts["channel_buffer"] is not None
                else max(3.0 * float(opts["min_el_ch"]), 2.0 * self.h0)
            )
            components["ch"] = local_base.channel(
                elev_grid,
                flat_lines,
                float(opts["ch"]),
                float(opts["min_el_ch"]),
                buffer,
            )

        fill = (
            float(opts["sanitize_fill"])
            if opts["sanitize_fill"] is not None
            else (self.max_el if self.max_el is not None else self.h0)
        )
        if not components:
            grid = local_base.copy()
            grid.sanitize(
                float(opts["sanitize_fill"]) if opts["sanitize_fill"] is not None else self.h0
            )
        else:
            names = list(components)
            grid = components[names[0]].copy()
            for name in names[1:]:
                grid = grid.min_with(components[name])
            grid.sanitize(fill)
        _, grid_max, _ = grid.stats()
        if upper_override is None:
            upper = self.max_el if self.max_el is not None else max(self.h0, float(grid_max))
        else:
            upper = upper_override
        grid.clamp_bounds(self.h0, max(upper, self.h0))
        if refinement_items:
            refine_grids = []
            effective_min = self.h0
            for item in refinement_items:
                zone: RefinementZone = item["zone"]
                refine_grids.append(
                    local_base.refinement_zone(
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
            components["refine"] = refine
            grid = grid.min_with(refine)
            grid.clamp_bounds(effective_min, max(upper, self.h0))
        limit = (
            self._max_iter if self._max_iter > 0 else max(100_000, int(grid.nx) * int(grid.ny) * 40)
        )
        iters = int(grid.limit_gradient(self.grade, int(limit)))
        if self.dt is not None:
            assert elev_grid is not None
            grid.limit_cfl(
                elev_grid,
                float(self.dt),
                float(self.min_cr),
                float(self.max_cr),
            )
            depth = np.maximum(-np.asarray(elev_grid.values(), dtype=np.float64), 1.0)
            speed = np.sqrt(9.807 * depth) + np.sqrt(9.807 / depth)
            floor = float(self.dt) * speed / float(self.max_cr)
            lower = _core.SizeGrid(grid.x().tolist(), grid.y().tolist(), (-floor).tolist())
            lower.limit_gradient(self.grade, int(limit))
            values = np.maximum(np.asarray(grid.values(), dtype=np.float64), -lower.values())
            grid = _core.SizeGrid(grid.x().tolist(), grid.y().tolist(), values.tolist())
            iters += int(grid.limit_gradient(self.grade, int(limit)))
        return grid, local_base, elev_grid, components, iters, float(upper)

    def _build_patch_specs(
        self,
        refinement_items: list[dict[str, Any]],
        nested_boxes: Any | None,
        nested_spacing: float | None,
        base_size: _core.SizeGrid,
        base_upper: float,
    ) -> list[dict[str, Any]]:
        domain = self.geodata.bounds
        default_box_spacing = self.spacing / 4.0
        box_specs = _normalize_nested_boxes(nested_boxes, default_box_spacing, nested_spacing)
        specs: list[dict[str, Any]] = []
        covered: set[int] = set()
        bx = np.asarray(base_size.x(), dtype=np.float64)
        by = np.asarray(base_size.y(), dtype=np.float64)
        bvals = np.asarray(base_size.values(), dtype=np.float64).reshape(len(by), len(bx))

        def local_max_bg(bbox: tuple[float, float, float, float]) -> float:
            x0, y0, x1, y1 = bbox
            xmask = (bx >= x0) & (bx <= x1)
            ymask = (by >= y0) & (by <= y1)
            candidates: list[np.ndarray] = []
            if xmask.any() and ymask.any():
                block = bvals[np.ix_(ymask, xmask)]
                candidates.append(block[np.isfinite(block)].ravel())
            gx = np.linspace(x0, x1, 3)
            gy = np.linspace(y0, y1, 3)
            mx, my = np.meshgrid(gx, gy)
            samples = np.asarray(base_size.interpolate(mx.ravel(), my.ravel()), dtype=np.float64)
            candidates.append(samples[np.isfinite(samples)])
            stacked = np.concatenate(candidates) if candidates else np.array([])
            if stacked.size == 0:
                return float(base_upper)
            return float(stacked.max())

        for box in box_specs:
            bbox = box["bbox"]
            x0 = max(domain[0], bbox[0])
            y0 = max(domain[1], bbox[1])
            x1 = min(domain[2], bbox[2])
            y1 = min(domain[3], bbox[3])
            if x1 <= x0 or y1 <= y0:
                continue
            matched: list[dict[str, Any]] = []
            for i, item in enumerate(refinement_items):
                rb = item["bbox"]
                if rb[0] <= x1 and rb[2] >= x0 and rb[1] <= y1 and rb[3] >= y0:
                    matched.append(item)
                    covered.add(i)
            specs.append(
                {
                    "bbox": (x0, y0, x1, y1),
                    "spacing": float(box["spacing"]),
                    "refinements": matched,
                    "kind": "explicit",
                    "tag": box.get("tag"),
                }
            )

        for i, item in enumerate(refinement_items):
            if i in covered:
                continue
            zone: RefinementZone = item["zone"]
            x0, y0, x1, y1 = item["bbox"]
            h_t = float(zone.h_target)
            buffer = float(zone.buffer)
            spacing = h_t if nested_spacing is None else min(h_t, float(nested_spacing))
            spacing = max(spacing, 1e-6)
            margin = buffer + 6.0 * spacing
            for _ in range(6):
                bx0 = max(domain[0], x0 - margin)
                by0 = max(domain[1], y0 - margin)
                bx1 = min(domain[2], x1 + margin)
                by1 = min(domain[3], y1 + margin)
                local_max = local_max_bg((bx0, by0, bx1, by1))
                if self.grade > 0.0:
                    needed = buffer + max(0.0, local_max - h_t) / self.grade * 1.15 + 6.0 * spacing
                else:
                    needed = buffer + 6.0 * spacing
                if needed <= margin + 0.25 * spacing:
                    margin = max(margin, needed)
                    break
                margin = needed
            bbox = (
                max(domain[0], x0 - margin),
                max(domain[1], y0 - margin),
                min(domain[2], x1 + margin),
                min(domain[3], y1 + margin),
            )
            specs.append(
                {
                    "bbox": bbox,
                    "spacing": spacing,
                    "refinements": [item],
                    "kind": "refinement",
                    "tag": zone.tag,
                }
            )
        return specs

    @property
    def grid(self) -> Any:
        """The active Rust sizing source (``SizeGrid`` or ``NestedSizeGrid``)."""
        return self._size_source

    @property
    def nested_grid(self) -> Any | None:
        """Underlying ``NestedSizeGrid`` when nested patches are active."""
        return self._nested_grid

    @property
    def is_nested(self) -> bool:
        return self._nested_grid is not None

    @property
    def nested_patches(self) -> list[dict[str, Any]]:
        return [dict(item) for item in self._patch_meta]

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
        """Local projection scale factor ``k`` on the background sizing grid."""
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
        if self._nested_grid is not None:
            vmin, vmax, mean = self._nested_grid.stats()
        else:
            vmin, vmax, mean = self._grid.stats()
        return {"min": float(vmin), "max": float(vmax), "mean": float(mean)}

    def sample(self, points: Any) -> Any:
        pts = np.asarray(points, dtype=np.float64)
        single = pts.ndim == 1
        flat = pts.reshape(-1, 2)
        vals = np.asarray(self._size_source.interpolate(flat[:, 0], flat[:, 1]), dtype=np.float64)
        return float(vals[0]) if single else vals

    def __call__(self, points: Any) -> Any:
        return self.sample(points)

    def _clone_with_grid(self, grid: _core.SizeGrid) -> EdgeFx:
        obj = object.__new__(EdgeFx)
        obj.__dict__.update(self.__dict__)
        obj._grid = grid
        obj._size_source = grid
        obj._nested_grid = None
        obj._patch_meta = []
        obj._values_cache = None
        return obj

    def blend(self, other: EdgeFx, weight: float) -> EdgeFx:
        """Linear blend with another EdgeFx on the same sizing grid."""
        if self.is_nested or other.is_nested:
            raise ValueError("blend is only supported for single-grid EdgeFx instances")
        grid = self._grid.blend(other.grid, float(weight))
        return self._clone_with_grid(grid)

    def nest_inside(self, nested: EdgeFx, mask: Any | None = None) -> EdgeFx:
        """Replace sizes inside a nested domain mask with another EdgeFx."""
        if self.is_nested or nested.is_nested:
            raise ValueError("nest_inside is only supported for single-grid EdgeFx instances")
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
        suffix = f", patches={len(self._patch_meta)}" if self.is_nested else ""
        return (
            f"EdgeFx(components=[{active}], h0={self.h0:g}, "
            f"min={stats['min']:.2f}, max={stats['max']:.2f}{suffix})"
        )
