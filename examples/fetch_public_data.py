#!/usr/bin/env python3
"""Reproducible public-data fetch helper for oceanmesh-rs examples and fixtures.

Sources
-------
* GSHHG full-resolution shorelines (Wessel & Smith) from SOEST/UH.
* GEBCO_2020 15 arc-second bathymetry subset via NOAA CoastWatch ERDDAP.
* SRTM15+ local/global NetCDF (`--bathy-source srtm15 --srtm15-path ...`).
* BATNAS GeoTIFF provided locally or by URL (`--bathy-source batnas ...`).
* OSM coastline ways via the Overpass API (`--land-source osm`; island polygons
  only, GSHHG is recommended for mainland domains).

Processed outputs are always standardized to:
    * land GeoJSON in EPSG:4326 (land polygons clipped to the bbox)
    * a north-up float32 GeoTIFF of bed elevation in metres, positive up
    * a small metadata JSON file

The script never commits large raw downloads to git; the repository fixture is
the small `sunda_banten` preset (~1 arc-minute bathy, simplified land).
"""

from __future__ import annotations

import argparse
import json
import math
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

GSHHG_URL = "https://www.soest.hawaii.edu/pwessel/gshhg/gshhg-shp-2.3.7.zip"
GEBCO_ERDDAP = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/GEBCO_2020.nc"
SRTM15_URL = "https://topex.ucsd.edu/pub/srtm15_plus/SRTM15_V2.7.nc"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"

PRESETS: dict[str, dict[str, Any]] = {
    "sunda": {
        "bbox": (104.85, -7.05, 106.35, -5.55),
        "simplify": 0.0015,
        "downsample": 1,
        "out": "data/processed",
    },
    "banten": {
        "bbox": (105.30, -6.80, 106.80, -5.60),
        "simplify": 0.0015,
        "downsample": 1,
        "out": "data/processed",
    },
    "sunda_banten": {
        "bbox": (105.05, -6.95, 106.65, -5.70),
        "simplify": 0.003,
        "downsample": 4,
        "out": "tests/fixtures",
    },
}


def _download(url: str, dest: Path, force: bool = False, timeout: int = 180) -> Path:
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"  cached {dest}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "oceanmesh-rs-data/0.1"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(request, timeout=timeout) as response, open(tmp, "wb") as out:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)
    print(f"  saved {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def _extract_gshhg_l1(zip_path: Path, cache: Path) -> Path:
    target = cache / "GSHHS_shp" / "f" / "GSHHS_f_L1.shp"
    if target.exists():
        return target
    print(f"  extracting {zip_path.name}")
    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if n.startswith("GSHHS_shp/f/GSHHS_f_L1.")]
        if not names:
            raise RuntimeError("GSHHS_f_L1 layer not found in archive")
        for name in names:
            zf.extract(name, cache)
    return target


def _fetch_gebco_netcdf(bbox: tuple[float, float, float, float], cache: Path, force: bool) -> Path:
    lon_min, lat_min, lon_max, lat_max = bbox
    name = f"gebco_{lon_min:.3f}_{lat_min:.3f}_{lon_max:.3f}_{lat_max:.3f}.nc"
    dest = cache / name
    subset = f"elevation[({lat_min}):1:({lat_max})][({lon_min}):1:({lon_max})]"
    url = f"{GEBCO_ERDDAP}?{urllib.parse.quote(subset, safe='()[]:')}"
    return _download(url, dest, force=force, timeout=300)


def _write_geotiff(
    elevation_north_up: np.ndarray,
    bounds: tuple[float, float, float, float],
    path: Path,
) -> tuple[int, int]:
    import rasterio
    from rasterio.transform import from_origin

    west, south, east, north = bounds
    ny, nx = elevation_north_up.shape
    dx = (east - west) / nx
    dy = (north - south) / ny
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "height": ny,
        "width": nx,
        "count": 1,
        "dtype": "float32",
        "crs": "EPSG:4326",
        "transform": from_origin(west, north, dx, dy),
        "nodata": float("nan"),
        "compress": "deflate",
        "tiled": False,
    }
    data = elevation_north_up.astype(np.float32)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data, 1)
    print(f"  wrote {path} ({nx}x{ny} px)")
    return ny, nx


def _array_to_geotiff(
    elevation: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    path: Path,
    downsample: int,
) -> tuple[int, int]:
    order = np.argsort(lat)
    lat = np.asarray(lat, dtype=np.float64)[order]
    lon_order = np.argsort(lon)
    lon = np.asarray(lon, dtype=np.float64)[lon_order]
    arr = np.asarray(elevation, dtype=np.float64)[np.ix_(order, lon_order)]
    arr = arr[::-1, :]  # north-up (row 0 = max latitude)
    lat = lat[::-1]
    step = max(1, int(downsample))
    arr = arr[::step, ::step]
    lat = lat[::step]
    lon = lon[::step]
    if len(lat) < 2 or len(lon) < 2:
        raise RuntimeError("bathymetry subset is too small after downsampling")
    dlat = abs(float(lat[1] - lat[0]))
    dlon = abs(float(lon[1] - lon[0]))
    west = float(lon[0] - 0.5 * dlon)
    east = float(lon[-1] + 0.5 * dlon)
    south = float(lat[-1] - 0.5 * dlat)
    north = float(lat[0] + 0.5 * dlat)
    return _write_geotiff(arr, (west, south, east, north), path)


def _netcdf_to_geotiff(nc_path: Path, out_path: Path, downsample: int) -> tuple[int, int]:
    import xarray as xr

    with xr.open_dataset(nc_path) as ds:
        lat_name = next(
            (n for n in ("latitude", "lat", "y") if n in ds.coords or n in ds.variables),
            None,
        )
        lon_name = next(
            (n for n in ("longitude", "lon", "x") if n in ds.coords or n in ds.variables),
            None,
        )
        var_name = next(
            (n for n in ("elevation", "z", "height", "topo") if n in ds.data_vars),
            None,
        )
        if lat_name is None or lon_name is None or var_name is None:
            raise RuntimeError(f"cannot identify lat/lon/elevation variables in {nc_path}")
        elevation = ds[var_name].values
        lat = ds[lat_name].values
        lon = ds[lon_name].values
        if elevation.ndim != 2:
            elevation = np.squeeze(elevation)
        if elevation.ndim != 2:
            raise RuntimeError("expected a 2-D elevation variable")
        # xarray order may be (lat, lon) or (lon, lat); normalize to (lat, lon).
        if elevation.shape == (len(lon), len(lat)) and elevation.shape != (len(lat), len(lon)):
            elevation = elevation.T
    return _array_to_geotiff(elevation, lat, lon, out_path, downsample)


def _clip_raster_to_geotiff(
    src_path: Path,
    out_path: Path,
    bbox: tuple[float, float, float, float],
    downsample: int,
    positive_down: bool,
) -> tuple[int, int]:
    import rasterio
    import rasterio.windows

    lon_min, lat_min, lon_max, lat_max = bbox
    with rasterio.open(src_path) as src:
        if src.transform.b != 0.0 or src.transform.d != 0.0:
            raise RuntimeError("rotated GeoTIFFs are not supported")
        if src.transform.e > 0.0:
            raise RuntimeError("south-up GeoTIFFs are not supported")
        win = rasterio.windows.from_bounds(lon_min, lat_min, lon_max, lat_max, src.transform)
        col0 = max(int(math.floor(win.col_off)), 0)
        row0 = max(int(math.floor(win.row_off)), 0)
        col1 = min(int(math.ceil(win.col_off + win.width)), src.width)
        row1 = min(int(math.ceil(win.row_off + win.height)), src.height)
        if col1 <= col0 or row1 <= row0:
            raise RuntimeError("source raster does not overlap the requested bbox")
        window = rasterio.windows.Window(col0, row0, col1 - col0, row1 - row0)
        masked = src.read(1, window=window, masked=True)
        arr = np.asarray(masked.filled(np.nan), dtype=np.float64)
        west, south, east, north = rasterio.windows.bounds(window, src.transform)
    step = max(1, int(downsample))
    if step > 1:
        arr = arr[::step, ::step]
        east = west + (east - west) * (arr.shape[1] / (col1 - col0))
        south = north - (north - south) * (arr.shape[0] / (row1 - row0))
    if positive_down:
        arr = -arr
    return _write_geotiff(arr, (west, south, east, north), out_path)


def _write_land_geojson(land: Any, path: Path) -> int:
    import geopandas as gpd
    from shapely.geometry import MultiPolygon, Polygon

    pieces = [g for g in getattr(land, "geoms", [land]) if isinstance(g, (Polygon, MultiPolygon))]
    polygons: list[Polygon] = []
    for piece in pieces:
        if isinstance(piece, MultiPolygon):
            polygons.extend(g for g in piece.geoms if not g.is_empty and g.area > 0)
        elif not piece.is_empty and piece.area > 0:
            polygons.append(piece)
    if not polygons:
        raise RuntimeError("no land polygons remain after clipping/simplification")
    gdf = gpd.GeoDataFrame(
        {"name": [f"land_{i}" for i in range(len(polygons))]},
        geometry=polygons,
        crs="EPSG:4326",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(path, driver="GeoJSON", RFC7946=True)
    size_kb = path.stat().st_size / 1024.0
    print(f"  wrote {path} ({len(polygons)} land polygons, {size_kb:.1f} KB)")
    return len(polygons)


def _build_gshhg_land(
    bbox: tuple[float, float, float, float],
    cache: Path,
    out_path: Path,
    simplify: float,
    force: bool,
) -> int:
    import pyogrio
    import shapely
    from shapely.geometry import box
    from shapely.ops import unary_union

    zip_path = _download(GSHHG_URL, cache / "gshhg-shp-2.3.7.zip", force=force, timeout=300)
    shp = _extract_gshhg_l1(zip_path, cache)
    lon_min, lat_min, lon_max, lat_max = bbox
    gdf = pyogrio.read_dataframe(str(shp), bbox=bbox)
    bbox_poly = box(*bbox)
    pieces = []
    for geom in gdf.geometry.values:
        valid = shapely.make_valid(geom)
        clipped = valid.intersection(bbox_poly)
        if not clipped.is_empty:
            pieces.append(clipped)
    land = unary_union(pieces)
    if simplify > 0.0:
        land = land.simplify(simplify, preserve_topology=True)
    land = shapely.make_valid(land).intersection(bbox_poly)
    return _write_land_geojson(land, out_path)


def _build_osm_land(
    bbox: tuple[float, float, float, float],
    cache: Path,
    out_path: Path,
    simplify: float,
    force: bool,
) -> int:
    import geopandas as gpd
    import shapely
    from shapely.geometry import LineString, box
    from shapely.ops import polygonize, unary_union

    lon_min, lat_min, lon_max, lat_max = bbox
    cache_file = cache / f"osm_coastline_{lon_min:.3f}_{lat_min:.3f}.json"
    if not cache_file.exists() or force:
        query = (
            "[out:json][timeout:180];"
            f'way["natural"="coastline"]({lat_min},{lon_min},{lat_max},{lon_max});'
            "out geom;"
        )
        data = urllib.parse.urlencode({"data": query}).encode()
        request = urllib.request.Request(
            OVERPASS_URL,
            data=data,
            headers={"User-Agent": "oceanmesh-rs-data/0.1"},
        )
        print("  querying Overpass for OSM coastline ways")
        with urllib.request.urlopen(request, timeout=240) as response:
            payload = response.read()
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_bytes(payload)
    raw = json.loads(cache_file.read_text())
    lines: list[LineString] = []
    for element in raw.get("elements", []):
        geometry = element.get("geometry") or []
        if len(geometry) >= 2:
            lines.append(LineString([(pt["lon"], pt["lat"]) for pt in geometry]))
    if not lines:
        raise RuntimeError("Overpass returned no coastline geometries")
    # Save coastline linework for inspection, then polygonize closed island rings.
    raw_gdf = gpd.GeoDataFrame(
        {"type": ["coastline"] * len(lines)}, geometry=lines, crs="EPSG:4326"
    )
    raw_gdf.to_file(cache / "osm_coastline.geojson", driver="GeoJSON")
    bbox_poly = box(*bbox)
    polys = [
        p
        for p in polygonize(unary_union([ln.intersection(bbox_poly) for ln in lines]))
        if p.area > 0 and p.area < 0.9 * bbox_poly.area
    ]
    land = unary_union(polys)
    if simplify > 0.0 and not land.is_empty:
        land = land.simplify(simplify, preserve_topology=True)
    print(
        "  note: OSM mode polygonizes closed island rings; mainland coastlines "
        "crossing the bbox require GSHHG or explicit land polygons"
    )
    return _write_land_geojson(shapely.make_valid(land), out_path)


def _fetch_bathy(
    source: str,
    bbox: tuple[float, float, float, float],
    cache: Path,
    out_path: Path,
    downsample: int,
    force: bool,
    args: argparse.Namespace,
) -> tuple[str, tuple[int, int]]:
    if source == "gebco":
        nc = _fetch_gebco_netcdf(bbox, cache, force)
        shape = _netcdf_to_geotiff(nc, out_path, downsample)
        return "GEBCO_2020 subset via NOAA CoastWatch ERDDAP (15 arc-sec)", shape
    if source == "srtm15":
        path = Path(args.srtm15_path) if args.srtm15_path else None
        if path is None and args.srtm15_url:
            path = _download(args.srtm15_url, cache / "SRTM15_global.nc", force=force, timeout=600)
        if path is None or not path.exists():
            raise FileNotFoundError(
                "SRTM15+ requires --srtm15-path pointing to SRTM15_V2.7.nc "
                f"(public global grid: {SRTM15_URL}) or --srtm15-url"
            )
        shape = _netcdf_to_geotiff(path, out_path, downsample)
        return f"SRTM15+ local NetCDF ({path.name})", shape
    if source == "batnas":
        path = Path(args.batnas_path) if args.batnas_path else None
        if path is None and args.batnas_url:
            path = _download(args.batnas_url, cache / "batnas_source.tif", force=force, timeout=600)
        if path is None or not path.exists():
            raise FileNotFoundError(
                "BATNAS requires --batnas-path (GeoTIFF from BIG/Ina-Geoportal) "
                "or --batnas-url; the helper clips it to the region and standardizes "
                "the vertical datum"
            )
        shape = _clip_raster_to_geotiff(
            path, out_path, bbox, downsample, positive_down=args.batnas_positive_down
        )
        return f"BATNAS local GeoTIFF ({path.name})", shape
    raise ValueError(f"unknown bathymetry source '{source}'")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", choices=sorted(PRESETS) + ["custom"], default="sunda_banten")
    parser.add_argument(
        "--bbox",
        nargs=4,
        type=float,
        metavar=("LON_MIN", "LAT_MIN", "LON_MAX", "LAT_MAX"),
        help="override geographic bbox (required for --region custom)",
    )
    parser.add_argument("--name", help="output file prefix (default: region)")
    parser.add_argument("--out", help="output directory")
    parser.add_argument("--cache", default=str(REPO_ROOT / "data" / "raw"))
    parser.add_argument("--land-source", choices=["gshhg", "osm"], default="gshhg")
    parser.add_argument("--bathy-source", choices=["gebco", "srtm15", "batnas"], default="gebco")
    parser.add_argument("--simplify", type=float, help="land simplification (degrees)")
    parser.add_argument("--downsample", type=int, help="bathy decimation factor")
    parser.add_argument("--srtm15-path", help="local SRTM15+ NetCDF path")
    parser.add_argument("--srtm15-url", help="URL for a global SRTM15+ NetCDF")
    parser.add_argument("--batnas-path", help="local BATNAS GeoTIFF path")
    parser.add_argument("--batnas-url", help="URL for a BATNAS GeoTIFF")
    parser.add_argument(
        "--batnas-positive-down",
        action="store_true",
        help="treat BATNAS values as depth positive down",
    )
    parser.add_argument("--force", action="store_true", help="re-download and overwrite")
    args = parser.parse_args(argv)

    preset = PRESETS.get(args.region, {})
    if args.bbox is not None:
        bbox = tuple(float(v) for v in args.bbox)
    elif "bbox" in preset:
        bbox = tuple(float(v) for v in preset["bbox"])
    else:
        parser.error("--region custom requires --bbox")
    if len(bbox) != 4 or not (bbox[0] < bbox[2] and bbox[1] < bbox[3]):
        parser.error("bbox must satisfy lon_min < lon_max and lat_min < lat_max")
    simplify = (
        float(args.simplify) if args.simplify is not None else float(preset.get("simplify", 0.0015))
    )
    downsample = (
        int(args.downsample) if args.downsample is not None else int(preset.get("downsample", 1))
    )
    name = args.name or args.region
    out_dir = Path(args.out) if args.out else REPO_ROOT / preset.get("out", "data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache)
    print(f"region={args.region} bbox={bbox} out={out_dir}")

    land_path = out_dir / f"{name}_land.geojson"
    bathy_path = out_dir / f"{name}_bathy.tif"
    land_url = GSHHG_URL if args.land_source == "gshhg" else OVERPASS_URL
    if args.land_source == "gshhg":
        n_land = _build_gshhg_land(bbox, cache, land_path, simplify, args.force)
    else:
        n_land = _build_osm_land(bbox, cache, land_path, simplify, args.force)

    bathy_desc, bathy_shape = _fetch_bathy(
        args.bathy_source, bbox, cache, bathy_path, downsample, args.force, args
    )
    metadata = {
        "name": name,
        "region": args.region,
        "bbox_lonlat": list(bbox),
        "land_source": args.land_source,
        "land_url": land_url,
        "land_simplify_deg": simplify,
        "land_polygon_count": n_land,
        "bathy_source": args.bathy_source,
        "bathy_description": bathy_desc,
        "bathy_downsample": downsample,
        "bathy_shape": list(bathy_shape),
        "vertical_convention": "bed elevation metres, positive up (negative below sea level)",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "notes": "Public data; see original dataset terms and citations. Not for navigation.",
    }
    meta_path = out_dir / f"{name}_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"wrote {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
