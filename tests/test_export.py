from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
from oceanmesh_rs import EdgeFx, GeoData, MeshGen
from oceanmesh_rs.plotting import plot_domain, plot_mesh, plot_quality, plot_size_function


def _small_mesh(geodata: GeoData):
    edgefx = EdgeFx(geodata, h0=700.0, max_el=2200.0, dis=0.08, wl=60.0, grade=0.2)
    mesh = MeshGen(geodata, edgefx, max_iter=10, seed=5).generate()
    return edgefx, mesh


def test_xarray_export(annulus_geodata: GeoData) -> None:
    _, mesh = _small_mesh(annulus_geodata)
    ds = mesh.to_xarray()
    assert ds.sizes["node"] == mesh.n_nodes
    assert ds.sizes["element"] == mesh.n_elements
    assert ds.sizes["vertex"] == 3
    assert np.allclose(ds["x"].values, mesh.x)
    assert np.allclose(ds["z"].values, mesh.z)
    assert int(ds["element_node"].values.max()) == mesh.n_nodes - 1
    assert float(ds["min_angle_deg"].min()) > 5.0
    assert 0.0 < float(ds["quality"].mean()) <= 1.0
    assert ds.attrs["n_elements"] == mesh.n_elements


def test_geojson_and_geopackage_export(annulus_geodata: GeoData, tmp_path: Path) -> None:
    import geopandas as gpd

    _, mesh = _small_mesh(annulus_geodata)
    geojson = tmp_path / "mesh.geojson"
    gpkg = tmp_path / "mesh.gpkg"
    mesh.to_geojson(geojson)
    mesh.to_geopackage(gpkg, layer="mesh_cells")
    assert geojson.exists() and geojson.stat().st_size > 1000
    assert gpkg.exists() and gpkg.stat().st_size > 1000

    gdf_json = gpd.read_file(geojson)
    gdf_gpkg = gpd.read_file(gpkg, layer="mesh_cells")
    assert len(gdf_json) == mesh.n_elements
    assert len(gdf_gpkg) == mesh.n_elements
    assert {"element_id", "z_mean", "min_angle_deg", "quality"}.issubset(gdf_json.columns)
    assert gdf_json.geometry.iloc[0].is_valid


def test_plotting_smoke(annulus_geodata: GeoData, tmp_path: Path) -> None:
    edgefx, mesh = _small_mesh(annulus_geodata)
    files = [
        tmp_path / "domain.png",
        tmp_path / "size_function.png",
        tmp_path / "mesh_z.png",
        tmp_path / "mesh_quality.png",
        tmp_path / "quality_hist.png",
    ]
    plot_domain(annulus_geodata, save=files[0])
    plot_size_function(edgefx, save=files[1])
    plot_mesh(mesh, color_by="z", save=files[2])
    plot_mesh(mesh, color_by="quality", save=files[3])
    plot_quality(mesh, save=files[4])
    for path in files:
        assert path.exists(), path
        assert path.stat().st_size > 5000, path
