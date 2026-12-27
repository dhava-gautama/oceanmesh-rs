from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from oceanmesh_rs import GeoData, MeshGen
from oceanmesh_rs.rasters import (
    RasterMosaic,
    blend_topobathy,
    contour_water_geometry,
    normalize_raster_sources,
    read_raster_mosaic,
    source_min_resolution_deg,
)
from rasterio.transform import from_origin

from .helpers import signed_areas

BBOX = (105.0, -6.0, 105.4, -5.6)


def _elev(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    return 250.0 * (lon - 105.2) + 150.0 * (lat + 5.8)


def _write_tiles(root: Path, *, crs: str | None = None) -> list[Path]:
    root.mkdir(parents=True, exist_ok=True)
    lon_min, lat_min, lon_max, lat_max = BBOX
    n = 50
    paths: list[Path] = []
    for iy in range(2):
        for ix in range(2):
            x0 = lon_min + ix * (lon_max - lon_min) / 2.0
            x1 = x0 + (lon_max - lon_min) / 2.0
            y0 = lat_min + iy * (lat_max - lat_min) / 2.0
            y1 = y0 + (lat_max - lat_min) / 2.0
            dx = (x1 - x0) / n
            dy = (y1 - y0) / n
            xs = x0 + (np.arange(n) + 0.5) * dx
            ys = y1 - (np.arange(n) + 0.5) * dy
            xx, yy = np.meshgrid(xs, ys)
            arr = _elev(xx, yy).astype(np.float32)
            path = root / f"tile_{iy}{ix}.tif"
            profile = {
                "driver": "GTiff",
                "height": n,
                "width": n,
                "count": 1,
                "dtype": "float32",
                "nodata": float("nan"),
                "transform": from_origin(x0, y1, dx, dy),
            }
            if crs is not None:
                profile["crs"] = crs
            with rasterio.open(path, "w", **profile) as dst:
                dst.write(arr, 1)
            paths.append(path)
    return paths


def _write_vrt(path: Path, tiles: list[Path], raster_size: int = 100) -> None:
    lon_min, lat_min, lon_max, lat_max = BBOX
    dx = (lon_max - lon_min) / raster_size
    dy = (lat_max - lat_min) / raster_size
    half = raster_size // 2
    sources = []
    for tile in tiles:
        with rasterio.open(tile) as ds:
            b = ds.bounds
        # Tile index in the 2x2 mosaic layout.
        col = 0 if b.left < 105.2 else 1
        row = 0 if b.top > -5.8 else 1
        xoff, yoff = col * half, row * half
        sources.append(
            f"""    <SimpleSource>
      <SourceFilename relativeToVRT="0">{tile}</SourceFilename>
      <SourceBand>1</SourceBand>
      <SourceProperties RasterXSize="{half}" RasterYSize="{half}" DataType="Float32"/>
      <SrcRect xOff="0" yOff="0" xSize="{half}" ySize="{half}"/>
      <DstRect xOff="{xoff}" yOff="{yoff}" xSize="{half}" ySize="{half}"/>
    </SimpleSource>"""
        )
    xml = f"""<VRTDataset rasterXSize="{raster_size}" rasterYSize="{raster_size}">
  <SRS>EPSG:4326</SRS>
  <GeoTransform>{lon_min}, {dx}, 0, {lat_max}, 0, {-dy}</GeoTransform>
  <VRTRasterBand dataType="Float32" band="1">
    <NoDataValue>nan</NoDataValue>
{chr(10).join(sources)}
  </VRTRasterBand>
</VRTDataset>
"""
    path.write_text(xml)


def _write_bathy(root: Path, *, depth_positive_down: bool = False) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    n = 20
    lon_min, lat_min, lon_max, lat_max = BBOX
    dx = (lon_max - lon_min) / n
    dy = (lat_max - lat_min) / n
    xs = lon_min + (np.arange(n) + 0.5) * dx
    ys = lat_max - (np.arange(n) + 0.5) * dy
    xx, yy = np.meshgrid(xs, ys)
    elev = -100.0 + 50.0 * (xx - lon_min) / (lon_max - lon_min)
    vals = -elev if depth_positive_down else elev
    path = root / "bathy.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=n,
        width=n,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        nodata=float("nan"),
        transform=from_origin(lon_min, lat_max, dx, dy),
    ) as dst:
        dst.write(vals.astype(np.float32), 1)
    return path


def test_normalize_sources_accepts_single_list_glob_dir_and_vrt(tmp_path: Path) -> None:
    tiles = _write_tiles(tmp_path / "tiles", crs="EPSG:4326")
    vrt = tmp_path / "all.vrt"
    _write_vrt(vrt, tiles)
    assert normalize_raster_sources(tiles[0]) == [tiles[0].resolve()]
    assert normalize_raster_sources(tiles) == sorted(p.resolve() for p in tiles)
    assert normalize_raster_sources(tmp_path / "tiles") == sorted(p.resolve() for p in tiles)
    assert normalize_raster_sources(str(tmp_path / "tiles" / "*.tif")) == sorted(
        p.resolve() for p in tiles
    )
    assert normalize_raster_sources(vrt) == [vrt.resolve()]
    assert source_min_resolution_deg(tiles) == pytest.approx(0.4 / 2 / 50)
    with pytest.raises(FileNotFoundError):
        normalize_raster_sources(tmp_path / "missing.tif")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError):
        normalize_raster_sources(empty)


def test_windowed_multitile_and_vrt_reads_match_analytic_surface(tmp_path: Path) -> None:
    tiles = _write_tiles(tmp_path / "tiles")  # DEMNAS-like: CRS omitted
    vrt = tmp_path / "mosaic.vrt"
    _write_vrt(vrt, tiles)

    # Coarse target resolution forces decimation of the fine synthetic tiles.
    mosaic = read_raster_mosaic(tmp_path / "tiles", BBOX, target_resolution=0.02)
    assert mosaic.values.shape == (20, 20)
    assert mosaic.bounds == BBOX
    assert mosaic.decimation >= 4.9
    assert len(mosaic.sources) == 4
    assert np.isfinite(mosaic.values).all()
    lon = 105.0 + (np.arange(20) + 0.5) * 0.02
    lat = -5.6 - (np.arange(20) + 0.5) * 0.02
    xx, yy = np.meshgrid(lon, lat)
    expected = _elev(xx, yy)
    assert np.allclose(mosaic.values, expected, atol=0.05)

    # VRT is windowed as a single source.
    from_vrt = read_raster_mosaic(vrt, BBOX, target_resolution=0.02)
    assert from_vrt.values.shape == mosaic.values.shape
    assert from_vrt.sources == ["mosaic.vrt"]
    assert np.allclose(from_vrt.values, mosaic.values, atol=0.05)

    # Auto resolution is bounded by max_pixels and never finer than the source.
    auto = read_raster_mosaic(tiles, BBOX, max_pixels=2500)
    assert auto.values.size <= 2500
    assert auto.decimation >= 1.0
    assert min(abs(auto.resolution[0]), abs(auto.resolution[1])) >= 0.004 - 1e-12
    with pytest.raises(ValueError, match="max_pixels"):
        read_raster_mosaic(tiles, BBOX, target_resolution=0.001, max_pixels=1000)


def test_topobathy_blend_smoothstep_and_nodata_fallback() -> None:
    bounds = (0.0, 0.0, 5.0, 1.0)
    transform = from_origin(0.0, 1.0, 1.0, 1.0)
    topo = RasterMosaic(
        values=np.array([[-5.0, 0.0, 5.0, np.nan, 3.0]]),
        bounds=bounds,
        transform=transform,
        resolution=(1.0, 1.0),
        crs="EPSG:4326",
        sources=["topo.tif"],
    )
    bathy = RasterMosaic(
        values=np.array([[-50.0, -50.0, -50.0, -40.0, np.nan]]),
        bounds=bounds,
        transform=transform,
        resolution=(1.0, 1.0),
        crs="EPSG:4326",
        sources=["bathy.tif"],
    )
    blended = blend_topobathy(topo, bathy, blend_level=0.0, blend_half_width=2.0)
    assert blended.values.shape == (1, 5)
    assert blended.values[0, 0] == pytest.approx(-50.0)  # bathy dominates below -2 m
    assert blended.values[0, 2] == pytest.approx(5.0)  # topo dominates above +2 m
    assert blended.values[0, 3] == pytest.approx(-40.0)  # topo nodata -> bathy
    assert blended.values[0, 4] == pytest.approx(3.0)  # bathy nodata -> topo
    # Near-zero DEMNAS sea-fill (0 m) must not overwrite valid negative
    # offshore bathymetry from the coarser bathy product.
    assert blended.values[0, 1] == pytest.approx(-50.0)
    assert np.isfinite(blended.values).all()
    with pytest.raises(ValueError):
        blend_topobathy(topo, bathy, blend_half_width=-1.0)


def test_contour_domain_extraction_and_blended_geodata(tmp_path: Path) -> None:
    tiles = _write_tiles(tmp_path / "dem", crs="EPSG:4326")
    vrt = tmp_path / "dem.vrt"
    _write_vrt(vrt, tiles)
    bathy = _write_bathy(tmp_path / "bathy")

    g0 = GeoData.from_files(
        BBOX,
        topo_path=vrt,
        bathy_path=bathy,
        contour_level=0.0,
        raster_resolution=0.01,
        blend_level=0.0,
        blend_half_width=2.0,
    )
    g10 = GeoData.from_files(
        BBOX,
        topo_path=vrt,
        bathy_path=bathy,
        contour_level=10.0,
        raster_resolution=0.01,
    )
    assert g0.has_elevation and g10.has_elevation
    assert g0.contour_level == 0.0 and g10.contour_level == 10.0
    assert g0.raster_resolution_deg == pytest.approx(0.01)

    def metric_area(g: GeoData) -> float:
        total = 0.0
        for ext, holes in g.polygons_m:
            x, y = ext[:, 0], ext[:, 1]
            total += 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
            for h in holes:
                hx, hy = h[:, 0], h[:, 1]
                total -= 0.5 * abs(np.dot(hx, np.roll(hy, -1)) - np.dot(hy, np.roll(hx, -1)))
        return total

    a0, a10 = metric_area(g0), metric_area(g10)
    assert a0 > 0.0
    assert a10 > a0 * 1.15, (a0, a10)  # +10 m inundation covers more area than 0 m
    assert len(g0.open_boundaries_m) >= 1
    # Blended elevation: topo dominates high land, bathy dominates deep water.
    land_pt = g0.to_metric(np.array([105.35, -5.65]))
    sea_pt = g0.to_metric(np.array([105.02, -5.98]))
    assert g0.sample_elevation(land_pt) > 2.0
    assert -110.0 < g0.sample_elevation(sea_pt) < 0.0

    # A contour-derived domain is meshable.
    mesh = MeshGen(g0, h=3000.0, max_iter=6, seed=1, max_points=60_000).generate()
    assert mesh.validate().valid
    assert mesh.n_elements > 10
    assert (signed_areas(mesh) > 0.0).all()

    # Sign handling for depth-positive-down rasters.
    depth_tile = _write_bathy(tmp_path / "depth", depth_positive_down=True)
    g_depth = GeoData.from_files(
        BBOX, bathy_path=depth_tile, raster_resolution=0.02, depth_positive_down=True
    )
    val = g_depth.sample_elevation(g_depth.to_metric(np.array([105.2, -5.8])))
    assert -120.0 < val < -40.0


def test_contour_geometry_direct() -> None:
    vals = np.full((4, 4), -5.0)
    vals[0, 0] = 10.0
    vals[1, 0] = 15.0
    mosaic = RasterMosaic(
        values=vals,
        bounds=(105.0, -6.0, 105.4, -5.6),
        transform=from_origin(105.0, -5.6, 0.1, 0.1),
        resolution=(0.1, 0.1),
        crs="EPSG:4326",
        sources=["x.tif"],
    )
    low = contour_water_geometry(mosaic, 0.0, BBOX)
    high = contour_water_geometry(mosaic, 12.0, BBOX)
    assert high.area > low.area
    assert not low.is_empty
    empty = RasterMosaic(
        values=np.full((2, 2), 5.0),
        bounds=BBOX,
        transform=from_origin(105.0, -5.6, 0.2, 0.2),
        resolution=(0.2, 0.2),
        crs="EPSG:4326",
        sources=["x.tif"],
    )
    with pytest.raises(ValueError, match="contour_level"):
        contour_water_geometry(empty, 0.0, BBOX)


def test_contour_mesh_with_narrow_fjords_is_valid(tmp_path: Path) -> None:
    bbox = (0.0, 0.0, 0.4, 0.4)
    n = 400
    step = 0.4 / n
    xs = (np.arange(n) + 0.5) * step
    ys = 0.4 - (np.arange(n) + 0.5) * step
    xx, yy = np.meshgrid(xs, ys)
    elev = np.full_like(xx, -50.0)
    fingers = (
        (xx >= 0.05)
        & (xx <= 0.35)
        & (yy >= 0.10)
        & (yy <= 0.30)
        & ((((xx - 0.05) / 0.006) % 2.0) < 0.5)
        & (((yy - 0.10) % 0.05) < 0.035)
    )
    elev[fingers] = 20.0
    raster = tmp_path / "fjord.tif"
    with rasterio.open(
        raster,
        "w",
        driver="GTiff",
        height=n,
        width=n,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        nodata=float("nan"),
        transform=from_origin(0.0, 0.4, step, step),
    ) as dst:
        dst.write(elev.astype(np.float32), 1)

    geodata = GeoData.from_files(
        bbox,
        bathy_path=raster,
        contour_level=0.0,
        raster_resolution=step,
        simplify_tolerance=0.001,
    )
    mesh = MeshGen(geodata, h=2000.0, max_iter=6, seed=1, max_points=80_000).generate()
    report = mesh.validate()
    assert report.valid, report.errors
    assert mesh.n_elements > 50
    assert mesh.quality()["min_area"] > 0.0
