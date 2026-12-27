"""Regression tests for topobathy seams, wet-node bounds, and nested islands."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from oceanmesh_rs import EdgeFx, GeoData, MeshGen
from oceanmesh_rs.edgefx import RefinementZone
from oceanmesh_rs.rasters import RasterMosaic
from rasterio.transform import from_origin

from .helpers import assert_mesh_invariants


def _mosaic(values: np.ndarray, bounds: tuple[float, float, float, float]) -> RasterMosaic:
    west, south, east, north = bounds
    ny, nx = values.shape
    return RasterMosaic(
        values=np.asarray(values, dtype=np.float64),
        bounds=bounds,
        transform=from_origin(west, north, (east - west) / nx, (north - south) / ny),
        resolution=((east - west) / nx, (north - south) / ny),
        crs="EPSG:4326",
        sources=["synthetic"],
    )


def _write_raster(
    path: Path,
    bbox: tuple[float, float, float, float],
    values: np.ndarray,
    *,
    nodata: float | None = None,
) -> Path:
    west, south, east, north = bbox
    ny, nx = values.shape
    profile = {
        "driver": "GTiff",
        "height": ny,
        "width": nx,
        "count": 1,
        "dtype": "float32",
        "crs": "EPSG:4326",
        "transform": from_origin(west, north, (east - west) / nx, (north - south) / ny),
    }
    if nodata is not None:
        profile["nodata"] = nodata
    with rasterio.open(path, "w", **profile) as ds:
        ds.write(values.astype(np.float32), 1)
    return path


def _write_land_geojson(path: Path, polygon: list[list[float]]) -> Path:
    payload = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {},
                "geometry": {"type": "Polygon", "coordinates": [polygon]},
            }
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_blend_sea_fill_does_not_overwrite_bathymetry_or_create_land() -> None:
    bounds = (105.0, -6.0, 105.1, -5.9)
    topo = _mosaic(np.array([[-4.0, 0.0, 0.05, 0.5, 5.0, np.nan, 3.0]]), bounds)
    bathy = _mosaic(np.array([[-60.0, -60.0, -60.0, -60.0, -60.0, -40.0, np.nan]]), bounds)
    blended = _blend_one_row(topo, bathy)
    assert blended[0, 0] == pytest.approx(-60.0)
    assert blended[0, 1] == pytest.approx(-60.0)  # sea-fill 0 -> bathy
    assert blended[0, 2] == pytest.approx(-60.0, abs=1.0)  # near-zero sea-fill -> bathy
    assert blended[0, 3] < 0.0  # low intertidal blends toward deep bathy
    assert blended[0, 4] == pytest.approx(5.0)
    assert blended[0, 5] == pytest.approx(-40.0)
    assert blended[0, 6] == pytest.approx(3.0)

    # Coarse bathy carrying positive land-bleed values must not turn DEMNAS
    # water sea-fill (0 m) into land.
    topo2 = _mosaic(np.array([[0.0, -3.0, 20.0, 0.0]]), bounds)
    bathy2 = _mosaic(np.array([[9.0, 12.0, 13.0, -25.0]]), bounds)
    out2 = _blend_one_row(topo2, bathy2)
    assert out2[0, 0] == pytest.approx(0.0)
    assert out2[0, 1] == pytest.approx(-3.0)
    assert out2[0, 2] == pytest.approx(20.0)
    assert out2[0, 3] == pytest.approx(-25.0)


def _blend_one_row(topo: RasterMosaic, bathy: RasterMosaic) -> np.ndarray:
    from oceanmesh_rs.rasters import blend_topobathy

    return blend_topobathy(topo, bathy, blend_level=0.0, blend_half_width=2.0).values


def _channel_rasters(tmp_path: Path):
    bbox = (105.0, -6.0, 105.03, -5.97)
    west, south, east, north = bbox
    n = 150
    xs = west + (np.arange(n) + 0.5) * (east - west) / n
    ys = north - (np.arange(n) + 0.5) * (north - south) / n
    xx, yy = np.meshgrid(xs, ys)
    topo = np.zeros((n, n), dtype=np.float32)
    island = (xx >= 105.011) & (xx <= 105.0135) & (yy >= -5.988) & (yy <= -5.982)
    mainland = (xx >= 105.017) & (yy >= -5.992) & (yy <= -5.976)
    topo[island] = 25.0
    topo[mainland] = 40.0
    topo_path = _write_raster(tmp_path / "demnas.tif", bbox, topo, nodata=float("nan"))

    # Coarse bathy product: negative offshore west, positive land-bleed east
    # (including across the narrow island-mainland channel).
    m = 16
    bx = west + (np.arange(m) + 0.5) * (east - west) / m
    by = north - (np.arange(m) + 0.5) * (north - south) / m
    bxx, _byy = np.meshgrid(bx, by)
    bathy = np.where(bxx < 105.006, -20.0, 8.0).astype(np.float32)
    bathy_path = _write_raster(tmp_path / "batnas.tif", bbox, bathy, nodata=float("nan"))
    return bbox, topo_path, bathy_path


def test_narrow_channel_stays_open_and_isolated_under_sea_fill_blend(
    tmp_path: Path,
) -> None:
    bbox, topo_path, bathy_path = _channel_rasters(tmp_path)
    geodata = GeoData.from_files(
        bbox,
        topo_path=topo_path,
        bathy_path=bathy_path,
        contour_level=0.0,
        raster_resolution=0.0002,
        blend_level=0.0,
        blend_half_width=2.0,
        simplify_tolerance=0.00005,
        pinch_buffer=1e-7,
    )
    from oceanmesh_rs import _core

    probes = geodata.to_metric(
        np.asarray(
            [
                [105.0122, -5.985],  # island land
                [105.0152, -5.985],  # narrow channel water
                [105.02, -5.985],  # mainland land
                [105.002, -5.985],  # offshore water
            ],
            dtype=np.float64,
        )
    )
    inside = _core.inpoly(probes, geodata.polygons_flat).tolist()
    assert inside == [False, True, False, True]
    island_hole = False
    for _ext, holes in geodata.polygons_m:
        for hole in holes:
            ring = np.asarray(hole, dtype=np.float64).reshape(-1, 2)
            if _core.inpoly(probes[:1], [(ring.ravel().tolist(), [])]).tolist()[0]:
                island_hole = True
    assert island_hole, "Pulau-like island was fused to the mainland"
    west_z = geodata.sample_elevation(probes[3:4])
    assert west_z[0] < -10.0, "sea-fill 0 overwrote valid negative bathymetry"

    mesh = MeshGen(geodata, h=140.0, max_iter=6, seed=1, max_points=60_000).generate()
    assert_mesh_invariants(mesh, min_angle_deg=3.0)
    assert mesh.z.max() <= 1e-9
    assert mesh.z.min() < -10.0
    assert len(mesh.boundary_loops()) >= 2
    elems = mesh.elements.astype(np.int64)
    centroids = mesh.nodes[elems].mean(axis=1)
    cm = geodata.to_metric(np.asarray([105.0152, -5.985], dtype=np.float64))
    assert np.any(np.linalg.norm(centroids - cm.reshape(1, 2), axis=1) < 250.0)


def test_contour_wet_nodes_clamped_but_wetting_domain_keeps_positive(tmp_path: Path) -> None:
    bbox = (105.0, -6.0, 105.06, -5.94)
    west, south, east, north = bbox
    n = 120
    xs = west + (np.arange(n) + 0.5) * (east - west) / n
    ys = north - (np.arange(n) + 0.5) * (north - south) / n
    xx, yy = np.meshgrid(xs, ys)
    topo = (-8.0 + 500.0 * (xx - 105.01) + 200.0 * (yy + 5.97)).astype(np.float32)
    topo = np.clip(topo, -8.0, 40.0)
    topo_path = _write_raster(tmp_path / "topo_ramp.tif", bbox, topo, nodata=float("nan"))
    bathy = np.full((8, 8), -30.0, dtype=np.float32)
    bathy_path = _write_raster(tmp_path / "bathy_flat.tif", bbox, bathy, nodata=float("nan"))

    g0 = GeoData.from_files(
        bbox,
        topo_path=topo_path,
        bathy_path=bathy_path,
        contour_level=0.0,
        raster_resolution=0.001,
        simplify_tolerance=0.0002,
        pinch_buffer=1e-7,
    )
    mesh0 = MeshGen(g0, h=500.0, max_iter=5, seed=3, max_points=60_000).generate()
    assert_mesh_invariants(mesh0, min_angle_deg=3.0)
    assert float(mesh0.z.max()) <= 1e-9
    assert float(mesh0.z.min()) < 0.0

    g10 = GeoData.from_files(
        bbox,
        topo_path=topo_path,
        bathy_path=bathy_path,
        contour_level=10.0,
        raster_resolution=0.001,
        simplify_tolerance=0.0002,
        pinch_buffer=1e-7,
    )
    mesh10 = MeshGen(g10, h=500.0, max_iter=5, seed=3, max_points=60_000).generate()
    assert_mesh_invariants(mesh10, min_angle_deg=3.0)
    assert float(mesh10.z.max()) > 0.0


def test_hybrid_land_path_with_topobathy_avoids_land_spikes(tmp_path: Path) -> None:
    bbox = (105.0, -6.0, 105.03, -5.97)
    _bbox, topo_path, bathy_path = _channel_rasters(tmp_path)
    land_path = _write_land_geojson(
        tmp_path / "coast.geojson",
        [
            [105.010, -5.990],
            [105.0145, -5.990],
            [105.0145, -5.980],
            [105.010, -5.980],
            [105.010, -5.990],
        ],
    )
    geodata = GeoData.from_files(
        bbox,
        land_path=land_path,
        topo_path=topo_path,
        bathy_path=bathy_path,
        raster_resolution=0.0002,
        pinch_buffer=1e-7,
    )
    assert geodata.contour_level is None
    mesh = MeshGen(geodata, h=160.0, max_iter=5, seed=2, max_points=60_000).generate()
    assert_mesh_invariants(mesh, min_angle_deg=3.0)
    assert float(mesh.z.max()) <= 1e-9
    assert len(mesh.boundary_loops()) >= 2


def test_raster_windows_use_fine_local_resolution(tmp_path: Path) -> None:
    bbox = (105.0, -6.0, 105.04, -5.96)
    coarse = _write_raster(
        tmp_path / "coarse.tif", bbox, np.full((10, 10), -10.0, dtype=np.float32)
    )
    fine_bbox = (105.015, -5.985, 105.025, -5.975)
    _write_raster(tmp_path / "fine.tif", fine_bbox, np.full((20, 20), -45.0, dtype=np.float32))
    geodata = GeoData.from_files(
        bbox,
        bathy_path=coarse,
        raster_resolution=0.004,
        raster_windows=[
            {"bbox": fine_bbox, "resolution": 0.0005, "bathy_path": tmp_path / "fine.tif"}
        ],
        pinch_buffer=1e-7,
    )
    assert len(geodata.raster_windows) == 1
    assert geodata.raster_windows[0]["resolution"] == pytest.approx(0.0005)
    inside = geodata.sample_elevation(
        geodata.to_metric(np.asarray([105.02, -5.98], dtype=np.float64))
    )
    outside = geodata.sample_elevation(
        geodata.to_metric(np.asarray([105.005, -5.965], dtype=np.float64))
    )
    assert inside == pytest.approx(-45.0, abs=1e-3)
    assert outside == pytest.approx(-10.0, abs=1e-3)


def test_nested_edgefx_resampling_preserves_local_island_channel() -> None:
    outer = np.array([[0.0, 0.0], [2400.0, 0.0], [2400.0, 1500.0], [0.0, 1500.0]])
    island = np.array([[200.0, 200.0], [350.0, 200.0], [350.0, 350.0], [200.0, 350.0]])
    gd = GeoData.from_planar([(outer, [island])])
    zone = RefinementZone(
        geometry=np.array([[120.0, 120.0], [520.0, 120.0], [520.0, 520.0], [120.0, 520.0]]),
        h_target=40.0,
        buffer=450.0,
        kind="polygon",
        tag="island_channel",
    )
    edgefx = EdgeFx(
        gd,
        h0=1000.0,
        max_el=2000.0,
        grade=0.2,
        refinements=[zone],
        nested=True,
    )
    assert edgefx.is_nested
    mesh = MeshGen(gd, edgefx, max_iter=8, seed=5, max_points=80_000).generate()
    assert_mesh_invariants(mesh, min_angle_deg=5.0)
    loops = mesh.boundary_loops()
    assert len(loops) >= 2, "local-resolution island was dropped by boundary filtering"
    island_loop = min(loops, key=len)
    assert len(island_loop) >= 8
    ring_pts = mesh.nodes[island_loop]
    edge_lens = np.linalg.norm(np.diff(np.vstack([ring_pts, ring_pts[:1]]), axis=0), axis=1)
    assert edge_lens.max() < 120.0, "island boundary was resampled at global h0"
    from oceanmesh_rs import _core

    inside = _core.inpoly(
        np.array([[260.0, 260.0], [380.0, 260.0]]),
        gd.polygons_flat,
    )
    assert inside.tolist() == [False, True]
    assert np.any(np.linalg.norm(mesh.nodes - np.array([380.0, 260.0]), axis=1) < 80.0)
