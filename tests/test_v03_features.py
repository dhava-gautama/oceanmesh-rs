"""Tests for v0.3 features: nested sizing, auto-CRS, labels, raster sampling,
FV diagnostics/optimization, clipping, exploration, and progress callbacks."""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path

import numpy as np
import pytest
import rasterio
from oceanmesh_rs import EdgeFx, GeoData, Mesh, MeshGen
from oceanmesh_rs.edgefx import RefinementZone
from oceanmesh_rs.geodata import ConstraintLine, OpenBoundary
from rasterio.transform import from_origin

from .helpers import assert_mesh_invariants, signed_areas


def _rect(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)


@pytest.fixture(scope="module")
def nested_geodata() -> GeoData:
    outer = _rect(0.0, 0.0, 60_000.0, 40_000.0)
    ys = np.linspace(0.0, 40_000.0, 21)
    xs = np.linspace(0.0, 60_000.0, 31)
    yy, _ = np.meshgrid(ys, xs, indexing="ij")
    elevation = -20.0 - 0.0005 * yy
    return GeoData.from_planar(
        [outer],
        open_boundaries=[
            OpenBoundary(np.array([[0.0, 0.0], [60_000.0, 0.0]]), label="south_open"),
            OpenBoundary(np.array([[0.0, 40_000.0], [60_000.0, 40_000.0]]), label="north_open"),
        ],
        elevation=elevation,
        elevation_bounds=(0.0, 0.0, 60_000.0, 40_000.0),
    )


@pytest.fixture(scope="module")
def geo_geodata(tmp_path_factory: pytest.TempPathFactory) -> GeoData:
    root = tmp_path_factory.mktemp("v03_geo")
    land = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [105.08, -6.0],
                            [105.12, -6.0],
                            [105.12, -5.8],
                            [105.08, -5.8],
                            [105.08, -6.0],
                        ]
                    ],
                },
            }
        ],
    }
    land_path = root / "land.geojson"
    land_path.write_text(json.dumps(land))
    bbox = (105.0, -6.0, 105.12, -5.8)
    return GeoData.from_files(
        bbox,
        land_path=land_path,
        open_boundaries=[
            OpenBoundary(np.array([[105.0, -6.0], [105.0, -5.8]]), label="west_open"),
            OpenBoundary(np.array([[105.0, -6.0], [105.12, -6.0]]), label="south_open"),
        ],
        constraints=[
            ConstraintLine(
                np.array([[105.02, -5.96], [105.06, -5.90]]),
                tag="channel",
                crs="EPSG:4326",
            )
        ],
    )


# ---------------------------------------------------------------- nested sizing
def test_nested_sizing_patch_gradient_and_determinism(nested_geodata: GeoData) -> None:
    zone = RefinementZone(
        geometry=_rect(22_000.0, 14_000.0, 30_000.0, 22_000.0),
        h_target=180.0,
        buffer=600.0,
        kind="polygon",
        tag="port_basin",
    )
    edgefx = EdgeFx(
        nested_geodata,
        h0=1200.0,
        max_el=2000.0,
        dis=0.1,
        grade=0.2,
        refinements=[zone],
    )
    assert edgefx.is_nested
    assert len(edgefx.nested_patches) == 1
    patch = edgefx.nested_patches[0]
    assert patch["tag"] == "port_basin"
    assert patch["spacing"] == pytest.approx(180.0)
    assert edgefx.sample([26_000.0, 18_000.0]) == pytest.approx(180.0, rel=0.02)
    far = edgefx.sample([1_000.0, 39_000.0])
    assert 1000.0 <= far <= 2000.0

    bx0, by0, bx1, by1 = patch["bbox"]
    cy = 0.5 * (by0 + by1)
    samples = 40
    xs = np.linspace(max(bx0, 0.0), min(bx1, 60_000.0), samples)
    values = np.asarray(edgefx.sample(np.column_stack([xs, np.full_like(xs, cy)])))
    step = xs[1] - xs[0]
    diffs = np.abs(np.diff(values))
    assert np.all(diffs <= 0.2 * step + 1e-6 * values.max())
    # Continuity right at the patch boundary: inside patch sample equals base.
    eps = 0.25
    for y in np.linspace(by0 + 10.0, by1 - 10.0, 5):
        inside = edgefx.sample([bx0 + eps, y])
        outside = edgefx.sample([bx0 - eps, y])
        assert abs(inside - outside) <= 0.2 * 2.0 * eps + 1e-6

    gen = MeshGen(nested_geodata, edgefx, max_iter=6, seed=13)
    mesh_a = gen.generate()
    mesh_b = gen.generate()
    assert_mesh_invariants(mesh_a, min_angle_deg=5.0)
    assert np.array_equal(mesh_a.nodes, mesh_b.nodes)
    assert np.array_equal(mesh_a.elements, mesh_b.elements)
    labels = {ns.label for ns in mesh_a.open_nodestrings if ns.label}
    assert {"south_open", "north_open"} <= labels


def test_explicit_nested_boxes_create_patches(nested_geodata: GeoData) -> None:
    edgefx = EdgeFx(
        nested_geodata,
        h0=1500.0,
        max_el=2500.0,
        grade=0.2,
        nested_boxes=[{"geometry": (15000.0, 10000.0, 30000.0, 25000.0), "spacing": 300.0}],
        nested=True,
    )
    assert edgefx.is_nested
    assert len(edgefx.nested_patches) == 1
    assert edgefx.sample([22000.0, 17000.0]) == pytest.approx(1500.0, rel=0.05)


# --------------------------------------------------------------- auto-CRS inputs
def test_refinement_and_constraint_auto_crs(geo_geodata: GeoData) -> None:
    from shapely.geometry import Polygon

    zones = [
        RefinementZone(
            geometry=np.array([[105.01, -5.98], [105.06, -5.98], [105.06, -5.92], [105.01, -5.92]]),
            h_target=200.0,
            buffer=200.0,
            kind="polygon",
            crs="EPSG:4326",
            tag="explicit_crs",
        ),
        RefinementZone(
            geometry=Polygon([(105.01, -5.98), (105.06, -5.98), (105.06, -5.92), (105.01, -5.92)]),
            h_target=250.0,
            buffer=200.0,
            tag="shapely_auto_crs",
        ),
        RefinementZone(
            geometry=json.dumps(
                {
                    "type": "Feature",
                    "properties": {},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [
                            [
                                [105.01, -5.98],
                                [105.06, -5.98],
                                [105.06, -5.92],
                                [105.01, -5.92],
                                [105.01, -5.98],
                            ]
                        ],
                    },
                }
            ),
            h_target=300.0,
            buffer=200.0,
            tag="geojson_auto_crs",
        ),
    ]
    for zone in zones:
        edgefx = EdgeFx(
            geo_geodata,
            h0=800.0,
            max_el=1500.0,
            grade=0.2,
            refinements=[zone],
            nested=True,
        )
        assert edgefx.is_nested
        assert len(edgefx.nested_patches) == 1
        center = geo_geodata.to_metric(np.array([105.035, -5.95]))
        value = edgefx.sample(center)
        assert value < 0.5 * 800.0
    assert len(geo_geodata.constraints_m) == 1
    line = geo_geodata.constraints_m[0][0]
    lonlat = geo_geodata.to_lonlat(line)
    assert lonlat[0] == pytest.approx([105.02, -5.96], abs=1e-6)
    assert lonlat[-1] == pytest.approx([105.06, -5.90], abs=1e-6)

    edgefx = EdgeFx(
        geo_geodata,
        h0=800.0,
        max_el=1500.0,
        grade=0.2,
        refinements=[zones[0]],
        nested=True,
    )
    mesh = MeshGen(geo_geodata, edgefx, max_iter=7, seed=9).generate()
    assert_mesh_invariants(mesh, min_angle_deg=5.0)
    assert any(group.tag == "channel" for group in mesh.constraint_groups)
    labels = {ns.label for ns in mesh.open_nodestrings if ns.label}
    assert {"west_open", "south_open"} <= labels
    assert mesh.crs == geo_geodata.projection


# -------------------------------------------------------- named boundary labels
def test_named_open_boundary_labels_roundtrip_formats(
    nested_geodata: GeoData, tmp_path: Path
) -> None:
    edgefx = EdgeFx(nested_geodata, h0=1500.0, max_el=2500.0, grade=0.2)
    mesh = MeshGen(nested_geodata, edgefx, max_iter=6, seed=5).generate()
    assert_mesh_invariants(mesh)
    open_labels = [ns.label for ns in mesh.open_nodestrings]
    assert "south_open" in open_labels
    assert "north_open" in open_labels

    f14 = tmp_path / "mesh.fort.14"
    gr3 = tmp_path / "mesh.gr3"
    msh = tmp_path / "mesh.msh"
    mike = tmp_path / "mesh.mesh"
    mesh.write_fort14(f14)
    mesh.write_gr3(gr3)
    mesh.write_msh(msh)
    mesh.write_mike21(mike)
    expected_labels = sorted(label for label in open_labels if label)
    for path in (f14, gr3, msh, mike):
        back = Mesh.read(path)
        if path != mike:
            assert sorted(ns.label for ns in back.open_nodestrings if ns.label) == expected_labels
            assert [ns.tag for ns in back.nodestrings] == [ns.tag for ns in mesh.nodestrings]
        else:
            assert back.n_nodes == mesh.n_nodes and back.n_elements == mesh.n_elements
            assert back.open_nodestrings

    ugrid = tmp_path / "mesh.nc"
    mesh.write_ugrid(ugrid)
    import netCDF4

    with netCDF4.Dataset(ugrid) as ds:
        assert "mesh2d_nodestring_nodes" in ds.variables
        assert "mesh2d_nodestring_type" in ds.variables
        assert "mesh2d_nodestring_label" in ds.variables
        labels = [
            netCDF4.chartostring(row).item().decode("utf-8")
            if hasattr(netCDF4.chartostring(row).item(), "decode")
            else str(netCDF4.chartostring(row).item())
            for row in ds.variables["mesh2d_nodestring_label"][:]
        ]
        nonempty = [label for label in labels if label]
        assert "south_open" in nonempty
        assert "north_open" in nonempty
        types = np.asarray(ds.variables["mesh2d_nodestring_type"][:])
        assert set(types.tolist()) <= {0, 1}
        assert 1 in types.tolist()


# --------------------------------------------------------------- raster sampling
def _write_linear_tiles(root: Path, bbox: tuple[float, float, float, float]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    lon_min, lat_min, lon_max, lat_max = bbox
    n = 80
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
            arr = (0.02 + 0.5 * (xx - lon_min) + 0.2 * (yy - lat_min)).astype(np.float32)
            path = root / f"rough_{iy}{ix}.tif"
            with rasterio.open(
                path,
                "w",
                driver="GTiff",
                height=n,
                width=n,
                count=1,
                dtype="float32",
                crs="EPSG:4326",
                transform=from_origin(x0, y1, dx, dy),
            ) as dst:
                dst.write(arr, 1)


def test_sample_raster_multi_tile_and_nodata_fill(geo_geodata: GeoData, tmp_path: Path) -> None:
    edgefx = EdgeFx(geo_geodata, h0=1000.0, max_el=1500.0, grade=0.2)
    mesh = MeshGen(geo_geodata, edgefx, max_iter=6, seed=4).generate()
    tiles_root = tmp_path / "roughness"
    bbox = (105.0, -6.0, 105.12, -5.8)
    _write_linear_tiles(tiles_root, bbox)
    values = mesh.sample_raster(tiles_root, fill=-1.0, resampling="bilinear")
    assert values.shape == (mesh.n_nodes,)
    assert np.isfinite(values).all()
    lonlat = geo_geodata.to_lonlat(mesh.nodes)
    expected = 0.02 + 0.5 * (lonlat[:, 0] - 105.0) + 0.2 * (lonlat[:, 1] + 6.0)
    # Tiles have finite values everywhere inside the domain bbox.
    inside = (
        (lonlat[:, 0] >= 105.001)
        & (lonlat[:, 0] <= 105.099)
        & (lonlat[:, 1] >= -5.999)
        & (lonlat[:, 1] <= -5.801)
    )
    assert inside.any()
    assert np.allclose(values[inside], expected[inside], atol=3e-3)

    # Single-tile source with nodata region exercises fallback modes.
    single = tmp_path / "single_nodata.tif"
    arr = np.full((40, 40), 2.0, dtype=np.float32)
    arr[:, :20] = np.nan
    with rasterio.open(
        single,
        "w",
        driver="GTiff",
        height=40,
        width=40,
        count=1,
        dtype="float32",
        nodata=float("nan"),
        crs="EPSG:4326",
        transform=from_origin(105.0, -5.8, 0.12 / 40.0, 0.2 / 40.0),
    ) as dst:
        dst.write(arr, 1)
    mean_vals = mesh.sample_raster(single, fill="mean")
    median_vals = mesh.sample_raster(single, fill="median")
    numeric_vals = mesh.sample_raster(single, fill=7.5)
    none_vals = mesh.sample_raster(single, fill=None)
    assert np.isfinite(mean_vals).all()
    assert np.isfinite(median_vals).all()
    assert np.isfinite(numeric_vals).all()
    assert np.isnan(none_vals).any()
    assert (numeric_vals == 7.5).sum() > 0
    assert np.allclose(numeric_vals[np.isfinite(none_vals)], 2.0)


# ---------------------------------------------------------- FV quality/optimizer
def test_quality_reports_obtuse_and_fv_metrics(nested_geodata: GeoData) -> None:
    edgefx = EdgeFx(nested_geodata, h0=1500.0, max_el=2500.0, grade=0.2)
    mesh = MeshGen(nested_geodata, edgefx, max_iter=6, seed=2).generate()
    q = mesh.quality()
    for key in (
        "obtuse_count",
        "obtuse_fraction",
        "severely_obtuse_count",
        "severely_obtuse_fraction",
        "fv_orthogonality_mean_deg",
        "fv_orthogonality_max_deg",
        "fv_circumcenter_offset_mean",
        "fv_circumcenter_offset_max",
    ):
        assert key in q
    assert 0 <= q["obtuse_count"] <= q["n_elements"]
    assert q["obtuse_fraction"] == pytest.approx(q["obtuse_count"] / q["n_elements"])
    assert 0 <= q["severely_obtuse_count"] <= q["obtuse_count"]
    assert q["severely_obtuse_fraction"] == pytest.approx(
        q["severely_obtuse_count"] / q["n_elements"]
    )
    assert q["fv_orthogonality_mean_deg"] <= q["fv_orthogonality_max_deg"] + 1e-9
    assert q["fv_circumcenter_offset_mean"] <= q["fv_circumcenter_offset_max"] + 1e-9
    assert q["cfl_dt"] > 0.0


def test_quality_obtuse_thresholds() -> None:
    from oceanmesh_rs import _core

    for angle_deg, expected_obtuse, expected_severe in ((90.0, 0, 0), (100.0, 1, 0), (130.0, 1, 1)):
        angle = np.deg2rad(angle_deg)
        nodes = np.array([[0.0, 0.0], [1.0, 0.0], [np.cos(angle), np.sin(angle)]])
        inner = _core.Mesh("triangle", nodes, np.full(3, -1.0), np.array([[0, 1, 2]]))
        q = Mesh(inner).quality()
        assert q["obtuse_count"] == expected_obtuse
        assert q["severely_obtuse_count"] == expected_severe
        assert q["obtuse_fraction"] == expected_obtuse
        assert q["severely_obtuse_fraction"] == expected_severe


def test_optimize_fv_flips_obtuse_quad_and_is_deterministic() -> None:
    from oceanmesh_rs import _core

    nodes = np.array([[0.0, 0.0], [10.0, 0.0], [8.6, 2.95], [4.0, 1.71]], dtype=np.float64)
    elements = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)

    def make_mesh() -> Mesh:
        inner = _core.Mesh(
            "quad",
            np.ascontiguousarray(nodes),
            np.full(len(nodes), -5.0),
            np.ascontiguousarray(elements),
        )
        mesh = Mesh(inner)
        mesh.orient_ccw()
        return mesh

    mesh = make_mesh()
    before = mesh.quality()
    report = mesh.optimize_fv(max_iter=4, smoothing=0.0)
    after = mesh.quality()
    assert report["flips"] >= 1
    assert after["max_angle_deg"] < before["max_angle_deg"] - 1.0
    assert np.all(signed_areas(mesh) > 0.0)
    assert mesh.validate().valid

    again = make_mesh()
    again_report = again.optimize_fv(max_iter=4, smoothing=0.0)
    assert report == again_report
    assert np.array_equal(mesh.nodes, again.nodes)
    assert np.array_equal(mesh.elements, again.elements)


def test_optimize_fv_constraint_safe_and_deterministic(nested_geodata: GeoData) -> None:
    outer = _rect(0.0, 0.0, 20_000.0, 12_000.0)
    gd = GeoData.from_planar(
        [outer],
        open_boundaries=[OpenBoundary(np.array([[0.0, 0.0], [20_000.0, 0.0]]), label="inlet")],
        constraints=[
            ConstraintLine(np.array([[2_000.0, 6_000.0], [10_000.0, 6_000.0]]), tag="wall")
        ],
        elevation=np.full((8, 8), -25.0),
        elevation_bounds=(0.0, 0.0, 20_000.0, 12_000.0),
    )
    edgefx = EdgeFx(gd, h0=700.0, max_el=1400.0, grade=0.2)
    mesh = MeshGen(gd, edgefx, max_iter=8, seed=17).generate()
    assert_mesh_invariants(mesh)
    before_edges = mesh.constraint_edges.copy()
    before_groups = [(g.tag, g.closed, g.nodes.copy()) for g in mesh.constraint_groups]
    before_min = mesh.quality()["min_angle_deg"]
    report = mesh.optimize_fv(max_iter=4, min_angle_deg=20.0)
    assert_mesh_invariants(mesh)
    assert report["iterations"] >= 1
    assert np.array_equal(mesh.constraint_edges, before_edges)
    after_groups = [(g.tag, g.closed, g.nodes.copy()) for g in mesh.constraint_groups]
    assert len(after_groups) == len(before_groups)
    for (tag_b, closed_b, nodes_b), (tag_a, closed_a, nodes_a) in zip(
        before_groups, after_groups, strict=True
    ):
        assert tag_a == tag_b and closed_a == closed_b
        assert np.array_equal(nodes_a, nodes_b)
    if before_min >= 20.0:
        assert mesh.quality()["min_angle_deg"] >= 20.0 - 1e-6

    other = MeshGen(gd, edgefx, max_iter=8, seed=17).generate()
    other.optimize_fv(max_iter=4, min_angle_deg=20.0)
    assert np.array_equal(mesh.nodes, other.nodes)
    assert np.array_equal(mesh.elements, other.elements)


# ------------------------------------------------------------------------ clip
def test_clip_planar_rebuilds_nodestrings_and_preserves_constraints() -> None:
    outer = _rect(0.0, 0.0, 20_000.0, 12_000.0)
    gd = GeoData.from_planar(
        [outer],
        open_boundaries=[
            OpenBoundary(np.array([[0.0, 0.0], [20_000.0, 0.0]]), label="south_inlet"),
            OpenBoundary(np.array([[20_000.0, 0.0], [20_000.0, 12_000.0]]), label="east_inlet"),
        ],
        constraints=[
            ConstraintLine(np.array([[2_000.0, 6_000.0], [8_000.0, 6_000.0]]), tag="wall")
        ],
        elevation=np.full((8, 8), -30.0),
        elevation_bounds=(0.0, 0.0, 20_000.0, 12_000.0),
    )
    edgefx = EdgeFx(gd, h0=800.0, max_el=1600.0, grade=0.2)
    mesh = MeshGen(gd, edgefx, max_iter=8, seed=12).generate()
    assert_mesh_invariants(mesh)

    clip_polygon = np.array([[0.0, 0.0], [10_000.0, 0.0], [10_000.0, 12_000.0], [0.0, 12_000.0]])
    clipped = mesh.clip(clip_polygon)
    assert_mesh_invariants(clipped)
    assert clipped.n_nodes < mesh.n_nodes
    assert clipped.n_elements < mesh.n_elements
    labels = {ns.label for ns in clipped.open_nodestrings if ns.label}
    assert "south_inlet" in labels
    assert "east_inlet" not in labels
    assert any(g.tag == "wall" for g in clipped.constraint_groups)
    # All kept element centroids lie in the clip polygon.
    centroids = clipped.nodes[clipped.elements].mean(axis=1)
    assert np.all(centroids[:, 0] <= 10_000.0 + 1e-6)
    assert np.all(centroids[:, 0] >= -1e-6)
    # Elevations are preserved from the original node set.
    keyed = {
        (round(float(p[0]), 9), round(float(p[1]), 9)): float(z)
        for p, z in zip(mesh.nodes, mesh.z, strict=True)
    }
    for p, z in zip(clipped.nodes, clipped.z, strict=True):
        orig = keyed[(round(float(p[0]), 9), round(float(p[1]), 9))]
        assert z == pytest.approx(orig)

    # Constraint group support is preserved by a union/multi-polygon clip.
    gdf = clipped.to_geodataframe(lonlat=False)
    assert len(gdf) == clipped.n_elements


def test_clip_geographic_polygon_with_crs(geo_geodata: GeoData) -> None:
    edgefx = EdgeFx(geo_geodata, h0=1000.0, max_el=1500.0, grade=0.2)
    mesh = MeshGen(geo_geodata, edgefx, max_iter=7, seed=8).generate()
    clip_lonlat = np.array([[105.0, -6.0], [105.04, -6.0], [105.04, -5.8], [105.0, -5.8]])
    clipped = mesh.clip(clip_lonlat, crs="EPSG:4326")
    assert_mesh_invariants(clipped)
    assert clipped.crs == mesh.crs
    assert clipped.n_nodes < mesh.n_nodes
    centroids = clipped.nodes[clipped.elements].mean(axis=1)
    centroid_lonlat = geo_geodata.to_lonlat(centroids)
    assert centroid_lonlat[:, 0].max() <= 105.04 + 1e-7
    assert centroid_lonlat[:, 0].min() >= 105.0 - 1e-7
    labels = {ns.label for ns in clipped.open_nodestrings if ns.label}
    assert "west_open" in labels
    assert "south_open" in labels


# ------------------------------------------------------------------- progress
def test_generate_progress_callback_stages_and_errors(nested_geodata: GeoData) -> None:
    edgefx = EdgeFx(nested_geodata, h0=1500.0, max_el=2500.0, grade=0.2)
    events: list[dict[str, object]] = []
    mesh = MeshGen(nested_geodata, edgefx, max_iter=6, seed=3).generate(progress=events.append)
    stages = [event["stage"] for event in events]
    assert stages[0] == "resample"
    assert "poisson" in stages
    assert "relax" in stages
    assert stages[-1] == "finalize"
    relax_events = [event for event in events if event["stage"] == "relax"]
    assert relax_events
    assert [event["iteration"] for event in relax_events] == sorted(
        event["iteration"] for event in relax_events
    )
    assert relax_events[-1]["max_iterations"] == 6
    assert events[-1]["nodes"] == mesh.n_nodes
    assert events[-1]["elements"] == mesh.n_elements

    baseline = MeshGen(nested_geodata, edgefx, max_iter=6, seed=3).generate()
    assert np.array_equal(mesh.nodes, baseline.nodes)
    assert np.array_equal(mesh.elements, baseline.elements)

    def boom(_event: dict[str, object]) -> None:
        raise RuntimeError("abort callback")

    with pytest.raises(RuntimeError, match="abort callback"):
        MeshGen(nested_geodata, edgefx, max_iter=3, seed=3).generate(progress=boom)


def test_progress_callback_from_python_worker_thread(nested_geodata: GeoData) -> None:
    edgefx = EdgeFx(nested_geodata, h0=1500.0, max_el=2500.0, grade=0.2)
    events: list[str] = []
    errors: list[BaseException] = []
    worker_id: list[int] = []

    def callback(event: dict[str, object]) -> None:
        assert threading.get_ident() == worker_id[0]
        events.append(str(event["stage"]))

    def run() -> None:
        worker_id.append(threading.get_ident())
        try:
            MeshGen(nested_geodata, edgefx, max_iter=3, seed=4).generate(progress=callback)
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    thread.join(timeout=30)
    assert not thread.is_alive()
    assert not errors
    assert events[0] == "resample"
    assert events[-1] == "finalize"


# -------------------------------------------------------------------- explore
def test_explore_html_is_self_contained_and_deterministic(
    nested_geodata: GeoData, tmp_path: Path
) -> None:
    outer = _rect(0.0, 0.0, 20_000.0, 12_000.0)
    gd = GeoData.from_planar(
        [outer],
        constraints=[
            ConstraintLine(np.array([[2_000.0, 6_000.0], [8_000.0, 6_000.0]]), tag="wall")
        ],
    )
    edgefx = EdgeFx(gd, h0=1200.0, max_el=2000.0, grade=0.2)
    mesh = MeshGen(gd, edgefx, max_iter=6, seed=2).generate()
    html_path = tmp_path / "explore.html"
    html = mesh.explore(html_path, title="diagnostic")
    assert html_path.read_text() == html
    assert mesh.explore(title="diagnostic") == html
    assert "<!DOCTYPE html>" in html
    assert "mesh2d" not in html
    assert "min_angle_deg" in html
    assert "max_angle_deg" in html
    assert "rx0" in html
    assert "cfl_dt" in html
    assert "http://" not in html and "https://" not in html
    match = re.search(r"const DATA = (\{.*?\});\n", html)
    assert match is not None
    data = json.loads(match.group(1))
    assert len(data["elements"]) == mesh.n_elements
    assert len(data["constraint_edges"]) >= 1
    for metric in ("min_angle_deg", "max_angle_deg", "rx0", "cfl_dt"):
        assert metric in data["metrics"]
        assert len(data["metrics"][metric]) == mesh.n_elements
    limited = mesh.explore(max_elements=5)
    limited_match = re.search(r"const DATA = (\{.*?\});\n", limited)
    assert limited_match is not None
    limited_data = json.loads(limited_match.group(1))
    assert len(limited_data["elements"]) == 5


def test_nested_port_patch_inside_large_regional_domain_is_local() -> None:
    outer = _rect(0.0, 0.0, 300_000.0, 200_000.0)
    gd = GeoData.from_planar(
        [outer],
        open_boundaries=[OpenBoundary(np.array([[0.0, 0.0], [300_000.0, 0.0]]), label="south")],
    )
    port = _rect(148_000.0, 98_000.0, 152_000.0, 102_000.0)
    edgefx = EdgeFx(
        gd,
        h0=2000.0,
        max_el=3000.0,
        grade=0.2,
        refinements=[RefinementZone(port, 35.0, 200.0, kind="polygon", tag="port_basin")],
    )
    assert edgefx.is_nested
    assert len(edgefx.nested_patches) == 1
    patch = edgefx.nested_patches[0]
    assert patch["spacing"] == pytest.approx(35.0)
    bx0, by0, bx1, by1 = patch["bbox"]
    domain_area = 300_000.0 * 200_000.0
    patch_area = (bx1 - bx0) * (by1 - by0)
    # The fine patch covers a small fraction of the regional domain.
    assert patch_area < 0.05 * domain_area
    assert edgefx.sample([150_000.0, 100_000.0]) == pytest.approx(35.0, rel=0.02)
    stats = edgefx.stats()
    assert stats["min"] == pytest.approx(35.0, rel=0.02)
    assert stats["max"] <= 3000.0 + 1e-6
    mesh = MeshGen(gd, edgefx, max_iter=6, seed=7).generate()
    assert_mesh_invariants(mesh, min_angle_deg=5.0)
    assert mesh.open_nodestrings[0].label == "south"
