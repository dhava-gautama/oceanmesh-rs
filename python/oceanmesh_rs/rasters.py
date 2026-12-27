"""Windowed multi-tile / VRT raster ingestion and topobathy helpers.

All heavy raster work happens in Python with rasterio: tiles are read through
``from_bounds`` windows and ``out_shape`` decimation, so multi-gigabyte
high-resolution DEMs are never materialized at native resolution.
"""

from __future__ import annotations

import glob
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

Bounds = tuple[float, float, float, float]
_TIFF_SUFFIXES = {".tif", ".tiff", ".vrt"}


@dataclass
class RasterMosaic:
    """A north-up elevation raster on a regular lon/lat grid."""

    values: np.ndarray
    bounds: Bounds
    transform: Any
    resolution: tuple[float, float]
    crs: str
    sources: list[str]
    decimation: float = 1.0

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.values.shape[0]), int(self.values.shape[1]))


def normalize_raster_sources(source: Any) -> list[Path]:
    """Accept a file, directory, glob, VRT, or list of them and return sorted paths."""
    if source is None:
        return []
    paths: list[Path] = []
    if isinstance(source, (str, Path)):
        text = str(source)
        if any(ch in text for ch in "*?["):
            paths.extend(Path(p) for p in sorted(glob.glob(text, recursive=True)))
        else:
            path = Path(text)
            if path.is_dir():
                paths.extend(
                    sorted(
                        p
                        for p in path.iterdir()
                        if p.is_file() and p.suffix.lower() in _TIFF_SUFFIXES
                    )
                )
            elif path.is_file():
                paths.append(path)
            else:
                raise FileNotFoundError(f"raster source not found: {source}")
    elif isinstance(source, (list, tuple, set)):
        for item in source:
            paths.extend(normalize_raster_sources(item))
    else:
        raise TypeError(f"unsupported raster source type: {type(source)!r}")
    unique = sorted({p.resolve() for p in paths}, key=lambda p: str(p))
    if not unique:
        raise ValueError(f"no raster tiles found for source: {source}")
    return unique


def _looks_geographic(bounds: Bounds) -> bool:
    west, south, east, north = bounds
    return (
        -180.5 <= west <= 180.5
        and -180.5 <= east <= 180.5
        and -90.5 <= south <= 90.5
        and -90.5 <= north <= 90.5
    )


def _open_geographic(raw: Any) -> tuple[Any, bool]:
    """Return a rasterio dataset normalized to EPSG:4326 (or an owned WarpedVRT)."""
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT

    if raw.crs is None:
        if not _looks_geographic(tuple(raw.bounds)):
            raise ValueError(f"raster '{raw.name}' has no CRS and bounds do not look like lon/lat")
        return raw, False
    epsg = None
    try:
        epsg = raw.crs.to_epsg()
    except Exception:
        epsg = None
    if epsg == 4326:
        return raw, False
    vrt = WarpedVRT(raw, crs="EPSG:4326", resampling=Resampling.bilinear)
    return vrt, True


def source_min_resolution_deg(source: Any) -> float:
    """Smallest pixel size (degrees) among all source tiles."""
    paths = normalize_raster_sources(source)
    resolutions: list[float] = []
    import rasterio

    for path in paths:
        with rasterio.open(path) as raw:
            src, owned = _open_geographic(raw)
            try:
                resolutions.append(abs(float(src.res[0])))
            finally:
                if owned:
                    src.close()
    return min(resolutions) if resolutions else 0.0


def _auto_resolution(bbox: Bounds, max_pixels: int) -> float:
    lon_min, lat_min, lon_max, lat_max = bbox
    area = max((lon_max - lon_min) * (lat_max - lat_min), 1e-18)
    return float(np.sqrt(area / float(max_pixels)))


def read_raster_mosaic(
    source: Any,
    bbox: Bounds,
    *,
    target_resolution: float | None = None,
    max_pixels: int = 4_000_000,
    band: int = 1,
    positive_down: bool = False,
    scale: float = 1.0,
    offset: float = 0.0,
    resampling: str = "average",
) -> RasterMosaic:
    """Read a decimated, north-up mosaic of one or more tiles for ``bbox``.

    Reads each intersecting tile through a ``from_bounds`` window and an
    ``out_shape`` matching the target grid, so GDAL decimates during the read
    (using overviews when present).
    """
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.windows import Window, from_bounds

    paths = normalize_raster_sources(source)
    lon_min, lat_min, lon_max, lat_max = (float(v) for v in bbox)
    if not (lon_min < lon_max and lat_min < lat_max):
        raise ValueError("bbox must be (lon_min, lat_min, lon_max, lat_max)")
    if max_pixels < 1000:
        raise ValueError("max_pixels must be at least 1000")
    resampling_name = resampling.lower()
    resampling_map = {
        "nearest": Resampling.nearest,
        "bilinear": Resampling.bilinear,
        "average": Resampling.average,
        "cubic": Resampling.cubic,
    }
    if resampling_name not in resampling_map:
        raise ValueError(f"unknown raster resampling '{resampling}'")
    rs = resampling_map[resampling_name]

    # Establish common grid dimensions (bounded by max_pixels).
    if target_resolution is None:
        auto_target = _auto_resolution((lon_min, lat_min, lon_max, lat_max), max_pixels)
        source_min = source_min_resolution_deg(paths)
        resolution = max(auto_target, source_min)
    else:
        resolution = float(target_resolution)
        if not np.isfinite(resolution) or resolution <= 0.0:
            raise ValueError("target_resolution must be positive and finite")
        nx_est = int(np.ceil((lon_max - lon_min) / resolution))
        ny_est = int(np.ceil((lat_max - lat_min) / resolution))
        if nx_est * ny_est > max_pixels:
            raise ValueError(
                f"target_resolution={resolution} needs {nx_est * ny_est} pixels, "
                f"above max_pixels={max_pixels}"
            )

    width_deg = lon_max - lon_min
    height_deg = lat_max - lat_min
    nx = max(1, int(np.ceil(width_deg / resolution - 1e-9)))
    ny = max(1, int(np.ceil(height_deg / resolution - 1e-9)))
    if nx * ny > max_pixels:
        # Guard floating-point rounding at the cap.
        resolution = _auto_resolution((lon_min, lat_min, lon_max, lat_max), max_pixels)
        nx = max(1, int(np.ceil(width_deg / resolution - 1e-9)))
        ny = max(1, int(np.ceil(height_deg / resolution - 1e-9)))
    dx = width_deg / nx
    dy = height_deg / ny
    transform = from_origin(lon_min, lat_max, dx, dy)
    bounds = (lon_min, lat_min, lon_max, lat_max)
    values = np.full((ny, nx), np.nan, dtype=np.float64)

    info: list[tuple[float, str, Path]] = []
    for path in paths:
        with rasterio.open(path) as raw:
            src, owned = _open_geographic(raw)
            try:
                info.append((abs(float(src.res[0])), path.name, path))
            finally:
                if owned:
                    src.close()
    # Coarse tiles first, finer tiles last, so finer data overwrite overlaps.
    info.sort(key=lambda item: (-item[0], item[1]))

    used: list[str] = []
    decimations: list[float] = []
    for source_res, _name, path in info:
        with rasterio.open(path) as raw:
            src, owned = _open_geographic(raw)
            try:
                sb = src.bounds
                iw = max(lon_min, float(sb.left))
                ie = min(lon_max, float(sb.right))
                is_ = max(lat_min, float(sb.bottom))
                inn = min(lat_max, float(sb.top))
                if iw >= ie or is_ >= inn:
                    continue
                j0 = max(0, int(np.floor((iw - lon_min) / dx)))
                j1 = min(nx, int(np.ceil((ie - lon_min) / dx)))
                i0 = max(0, int(np.floor((lat_max - inn) / dy)))
                i1 = min(ny, int(np.ceil((lat_max - is_) / dy)))
                if j1 <= j0 or i1 <= i0:
                    continue
                win = from_bounds(iw, is_, ie, inn, src.transform)
                col0 = max(0, int(np.floor(win.col_off)))
                row0 = max(0, int(np.floor(win.row_off)))
                col1 = min(src.width, int(np.ceil(win.col_off + win.width)))
                row1 = min(src.height, int(np.ceil(win.row_off + win.height)))
                if col1 <= col0 or row1 <= row0:
                    continue
                swin = Window(col0, row0, col1 - col0, row1 - row0)
                th, tw = i1 - i0, j1 - j0
                arr = src.read(
                    band,
                    window=swin,
                    out_shape=(th, tw),
                    resampling=rs,
                    masked=True,
                )
                out = np.asarray(arr.filled(np.nan), dtype=np.float64)
                nodata = src.nodata
                if nodata is not None and np.isfinite(nodata):
                    out[out == float(nodata)] = np.nan
                out = out * float(scale) + float(offset)
                if positive_down:
                    out = -out
                valid = np.isfinite(out)
                block = values[i0:i1, j0:j1]
                block[valid] = out[valid]
                used.append(path.name)
                decimations.append(max(1.0, dx / source_res))
            finally:
                if owned:
                    src.close()

    if not used:
        raise ValueError("no raster sources overlap the requested bbox")
    return RasterMosaic(
        values=values,
        bounds=bounds,
        transform=transform,
        resolution=(dx, dy),
        crs="EPSG:4326",
        sources=used,
        decimation=float(np.mean(decimations)) if decimations else 1.0,
    )


def _smoothstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def blend_topobathy(
    topo: RasterMosaic | None,
    bathy: RasterMosaic | None,
    *,
    blend_level: float = 0.0,
    blend_half_width: float = 2.0,
) -> RasterMosaic:
    """Blend high-res topographic DEM with offshore bathymetry.

    Both inputs must share the same grid. Where both are valid:

    - topographic elevations at or below ``blend_level`` select valid negative
      bathymetry from ``bathy`` (so near-zero sea-fill in a DEM never
      overwrites offshore depths), falling back to the topographic water
      elevation if ``bathy`` has a non-negative/land-bleed value;
    - above ``blend_level``, a smoothstep weight over ``blend_half_width``
      blends from bathymetry (capped at the topographic elevation) to the
      topographic height, keeping positive overland elevations on land;
    - ``blend_half_width == 0`` selects bathymetry below the seam and
      topography above it.

    Nodata in either source falls back to the other source.
    """
    if topo is None and bathy is None:
        raise ValueError("blend_topobathy requires at least one raster")
    if topo is None:
        assert bathy is not None
        return replace(bathy, values=bathy.values.copy(), sources=list(bathy.sources))
    if bathy is None:
        return replace(topo, values=topo.values.copy(), sources=list(topo.sources))
    if topo.values.shape != bathy.values.shape:
        raise ValueError(
            f"topo shape {topo.values.shape} and bathy shape {bathy.values.shape} differ"
        )
    if not np.allclose(topo.bounds, bathy.bounds, atol=1e-12):
        raise ValueError("topo and bathy mosaics must share the same bounds")
    if blend_half_width < 0.0 or not np.isfinite(blend_half_width):
        raise ValueError("blend_half_width must be finite and non-negative")

    topo_v = topo.values
    bathy_v = bathy.values
    topo_ok = np.isfinite(topo_v)
    bathy_ok = np.isfinite(bathy_v)
    both = topo_ok & bathy_ok
    out = np.full(topo_v.shape, np.nan, dtype=np.float64)
    out[topo_ok & ~bathy_ok] = topo_v[topo_ok & ~bathy_ok]
    out[bathy_ok & ~topo_ok] = bathy_v[bathy_ok & ~topo_ok]
    if both.any():
        tv = topo_v[both]
        bv = bathy_v[both]
        sea = tv <= blend_level
        # On the sea side, use valid sub-seam bathymetry (so near-zero DEMNAS
        # sea-fill never overwrites negative BATNAS/GEBCO depths) but fall
        # back to the high-resolution topographic water elevation if the
        # coarser bathy product carries positive land-bleed values.
        bathy_water = sea & (bv < blend_level)
        topo_water = sea & ~bathy_water
        t = np.clip((tv - blend_level) / max(blend_half_width, 1e-12), 0.0, 1.0)
        weight = np.ones_like(tv)
        if blend_half_width > 0.0:
            weight = _smoothstep(t)
        bathy_safe = np.minimum(bv, tv)
        land_side = weight * tv + (1.0 - weight) * bathy_safe
        merged = np.where(bathy_water, bv, np.where(topo_water, tv, land_side))
        out[both] = merged
    return RasterMosaic(
        values=out,
        bounds=topo.bounds,
        transform=topo.transform,
        resolution=topo.resolution,
        crs=topo.crs,
        sources=list(topo.sources) + list(bathy.sources),
        decimation=min(topo.decimation, bathy.decimation),
    )


def contour_water_geometry(
    mosaic: RasterMosaic,
    contour_level: float,
    bbox: Bounds,
    *,
    simplify_tolerance: float = 0.0,
    min_area: float = 0.0,
) -> Any:
    """Extract a lon/lat water/inundation polygon for elevations <= contour_level."""
    import rasterio.features
    import shapely
    from shapely.geometry import box, shape
    from shapely.ops import unary_union

    lon_min, lat_min, lon_max, lat_max = bbox
    mask = np.isfinite(mosaic.values) & (mosaic.values <= float(contour_level))
    if not mask.any():
        raise ValueError(f"no raster cells satisfy elevation <= contour_level={contour_level}")
    geoms = [
        shape(geom)
        for geom, value in rasterio.features.shapes(
            mask.astype(np.uint8), mask=mask, transform=mosaic.transform
        )
        if int(value) == 1
    ]
    if not geoms:
        raise ValueError("contour mask produced no polygons")
    water = unary_union(geoms)
    bbox_poly = box(lon_min, lat_min, lon_max, lat_max)
    water = shapely.make_valid(water).intersection(bbox_poly)
    if min_area > 0.0:
        from shapely.geometry import MultiPolygon, Polygon

        parts: list[Any] = []
        raw_parts = list(water.geoms) if hasattr(water, "geoms") else [water]
        for part in raw_parts:
            if isinstance(part, Polygon) and part.area >= min_area:
                parts.append(part)
            elif isinstance(part, MultiPolygon):
                parts.extend(p for p in part.geoms if p.area >= min_area)
        water = unary_union(parts) if parts else shapely.geometry.GeometryCollection()
    if simplify_tolerance > 0.0 and not water.is_empty:
        water = water.simplify(simplify_tolerance, preserve_topology=True)
    water = shapely.make_valid(water)
    if water.is_empty:
        raise ValueError("contour polygon is empty after clipping/simplification")
    return water
