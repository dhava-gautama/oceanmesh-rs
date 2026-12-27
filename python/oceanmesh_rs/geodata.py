"""Geospatial preprocessing for oceanmesh-rs.

Heavy vector/raster I/O is kept in Python using standard wheel packages
(``pyogrio``/``shapely``, ``rasterio``, ``pyproj``). All meshing and sizing
numerics run in the Rust extension on a local metric projection.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from . import _core

PolygonSpec = tuple[np.ndarray, list[np.ndarray]]
Bounds = tuple[float, float, float, float]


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
    ) -> None:
        if not polygons_m:
            raise ValueError("water domain requires at least one polygon")
        self.polygons_m = polygons_m
        self.open_boundaries_m = [
            np.ascontiguousarray(line, dtype=np.float64) for line in open_boundaries_m
        ]
        self.bbox_m = _bbox_of_specs(polygons_m)
        self.projection = projection
        self.bbox_lonlat = bbox_lonlat
        self._elevation = elevation
        self._elevation_bounds = elevation_bounds
        self._elevation_pixel_centers = elevation_pixel_centers
        self._to_metric = to_metric
        self._to_lonlat = to_lonlat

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

    def to_metric(self, points_lonlat: Any) -> np.ndarray:
        pts = np.asarray(points_lonlat, dtype=np.float64)
        if self._to_metric is None:
            return pts
        single = pts.ndim == 1
        flat = pts.reshape(-1, 2)
        x, y = self._to_metric.transform(flat[:, 0], flat[:, 1])
        out = np.column_stack([x, y])
        return out[0] if single else out

    def to_lonlat(self, points_m: Any) -> np.ndarray:
        pts = np.asarray(points_m, dtype=np.float64)
        if self._to_lonlat is None:
            return pts
        single = pts.ndim == 1
        flat = pts.reshape(-1, 2)
        x, y = self._to_lonlat.transform(flat[:, 0], flat[:, 1])
        out = np.column_stack([x, y])
        return out[0] if single else out

    def sample_elevation(self, points_m: Any, fill: float = np.nan) -> np.ndarray:
        """Sample bed elevation (positive up, metres) at projected points."""
        pts = np.asarray(points_m, dtype=np.float64)
        single = pts.ndim == 1
        flat = pts.reshape(-1, 2)
        if self._elevation is None or self._elevation_bounds is None:
            out = np.full(len(flat), fill, dtype=np.float64)
            return out[0] if single else out
        source = flat if self._to_lonlat is None else self.to_lonlat(flat)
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
    ) -> GeoData:
        """Create a planar (metre-coordinate) domain for tests and local studies."""
        specs = _normalize_planar_polygons(polygons)
        lines = [
            np.asarray(line, dtype=np.float64).reshape(-1, 2) for line in (open_boundaries or [])
        ]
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
        )

    @classmethod
    def from_arrays(cls, *args: Any, **kwargs: Any) -> GeoData:
        """Alias for :meth:`from_planar`."""
        return cls.from_planar(*args, **kwargs)

    @classmethod
    def from_files(
        cls,
        bbox: tuple[float, float, float, float],
        land_path: str | Path | None = None,
        bathy_path: str | Path | None = None,
        *,
        open_boundaries: list[Any] | None = None,
        projection: str | None = None,
        depth_positive_down: bool = False,
        simplify_tolerance: float = 0.0,
        bathy_band: int = 1,
        bathy_scale: float = 1.0,
        bathy_offset: float = 0.0,
        pinch_buffer: float = 1e-7,
    ) -> GeoData:
        """Build a coastal domain from land polygons and a GeoTIFF bathymetry grid.

        Parameters
        ----------
        bbox:
            Geographic bounding box ``(lon_min, lat_min, lon_max, lat_max)``.
        land_path:
            Vector file readable by pyogrio/geopandas containing land polygons
            (e.g. a GSHHG land layer clipped to the region, or a GeoPackage).
        bathy_path:
            GeoTIFF of bed elevation (metres, positive up) such as GEBCO,
            SRTM15+ or BATNAS output. Set ``depth_positive_down=True`` for
            depth-positive products.
        open_boundaries:
            Optional explicit open-boundary polylines in lon/lat. By default,
            water-domain segments lying on the bounding-box edges are used.
        projection:
            Optional pyproj CRS string. Defaults to a local stereographic CRS
            centred on ``bbox``.
        """
        try:
            import pyogrio
            import rasterio
            import rasterio.windows
            import shapely
            from pyproj import CRS, Transformer
            from shapely.geometry import LineString, MultiLineString, box
            from shapely.ops import unary_union
        except ImportError as exc:  # pragma: no cover - exercised via extras install
            raise ImportError(
                "GeoData.from_files requires the 'geo' extra: pip install 'oceanmesh-rs[geo]'"
            ) from exc

        lon_min, lat_min, lon_max, lat_max = (float(v) for v in bbox)
        if not (lon_min < lon_max and lat_min < lat_max):
            raise ValueError("bbox must be (lon_min, lat_min, lon_max, lat_max)")
        bbox_poly = box(lon_min, lat_min, lon_max, lat_max)

        water = bbox_poly
        if land_path is not None:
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
            raise ValueError("land polygons cover the entire requested bbox")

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
        if open_boundaries is not None:
            for line in open_boundaries:
                arr = np.asarray(line, dtype=np.float64).reshape(-1, 2)
                if len(arr) >= 2:
                    lines_m.append(transform_ring(arr))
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

        elevation = None
        elevation_bounds = None
        if bathy_path is not None:
            with rasterio.open(str(bathy_path)) as src:
                if src.transform.b != 0.0 or src.transform.d != 0.0:
                    raise ValueError("rotated GeoTIFF transforms are not supported")
                if src.transform.e > 0.0:
                    raise ValueError("south-up GeoTIFFs are not supported")
                win = rasterio.windows.from_bounds(
                    lon_min, lat_min, lon_max, lat_max, src.transform
                )
                col0 = max(int(np.floor(win.col_off)), 0)
                row0 = max(int(np.floor(win.row_off)), 0)
                col1 = min(int(np.ceil(win.col_off + win.width)), src.width)
                row1 = min(int(np.ceil(win.row_off + win.height)), src.height)
                if col1 <= col0 or row1 <= row0:
                    raise ValueError("bathymetry raster does not overlap bbox")
                window = rasterio.windows.Window(col0, row0, col1 - col0, row1 - row0)
                masked = src.read(bathy_band, window=window, masked=True)
                arr = np.asarray(masked.filled(np.nan), dtype=np.float64)
                if src.nodata is not None and np.isfinite(src.nodata):
                    arr[arr == float(src.nodata)] = np.nan
                wb = rasterio.windows.bounds(window, src.transform)
                elevation_bounds = (float(wb[0]), float(wb[1]), float(wb[2]), float(wb[3]))
                arr = arr * bathy_scale + bathy_offset
                if depth_positive_down:
                    arr = -arr
                elevation = arr

        return cls(
            polygons_m,
            lines_m,
            projection=proj_crs.to_string(),
            bbox_lonlat=(lon_min, lat_min, lon_max, lat_max),
            elevation=elevation,
            elevation_bounds=elevation_bounds,
            to_metric=to_metric,
            to_lonlat=to_lonlat,
        )
