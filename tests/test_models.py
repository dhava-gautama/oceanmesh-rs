from __future__ import annotations

from pathlib import Path

import netCDF4
import numpy as np
import pytest
import xarray as xr
from oceanmesh_rs import EdgeFx, GeoData, Mesh, MeshGen

from .helpers import assert_mesh_invariants


def _mesh(geodata: GeoData, *, h0: float = 800.0) -> Mesh:
    edgefx = EdgeFx(geodata, h0=h0, max_el=3200.0, dis=0.12, wl=60.0, grade=0.2)
    return MeshGen(geodata, edgefx, max_iter=10, seed=5, max_points=80_000).generate()


def _unique_open_nodes(mesh: Mesh) -> list[int]:
    seen: set[int] = set()
    out: list[int] = []
    for ns in mesh.open_nodestrings:
        for node in ns.nodes.tolist():
            if node not in seen:
                seen.add(node)
                out.append(int(node))
    return out


def test_depth_and_elevation_sign_helpers(annulus_geodata: GeoData) -> None:
    mesh = _mesh(annulus_geodata)
    assert np.allclose(mesh.depth, -mesh.z)
    assert np.array_equal(mesh.elevation, mesh.z)
    copy = mesh.copy()
    copy.set_depth(mesh.depth, positive_down=True)
    assert np.allclose(copy.z, mesh.z)
    copy.set_depth(mesh.elevation, positive_down=False)
    assert np.allclose(copy.z, mesh.z)
    with pytest.raises(ValueError):
        copy.set_depth(np.zeros(3))


def test_ascii_model_exporters_roundtrip_and_signs(
    annulus_geodata: GeoData, tmp_path: Path
) -> None:
    mesh = _mesh(annulus_geodata)

    # MIKE 21 .mesh: bed elevation by default, explicit positive_down override.
    mike_path = tmp_path / "annulus.mesh"
    mesh.write_mike21(mike_path)
    mike = Mesh.read(mike_path)
    assert np.array_equal(mike.nodes, mesh.nodes)
    assert np.array_equal(mike.z, mesh.z)
    assert np.array_equal(mike.elements, mesh.elements)
    assert [ns.tag for ns in mike.nodestrings] == [ns.tag for ns in mesh.nodestrings]
    text = mike_path.read_text()
    assert "[MESH]" in text and "[NODES]" in text and "[ELEMENTS]" in text
    assert "[BOUNDARIES]" in text
    assert "\n1 2 " in text and "\n1 1 " in text
    first_node = text.split("[NODES]\n", 1)[1].splitlines()[0].split()
    assert float(first_node[3]) == pytest.approx(mesh.z[0])
    depth_path = tmp_path / "annulus_depth.mesh"
    mesh.write_mike21(depth_path, positive_down=True)
    depth_first = depth_path.read_text().split("[NODES]\n", 1)[1].splitlines()[0].split()
    assert float(depth_first[3]) == pytest.approx(-mesh.z[0])

    # FVCOM bundle: depth-positive-down _dep.dat (X Y H), 1-based grid, OBC list.
    fvcom_prefix = tmp_path / "fvcom"
    mesh.write_fvcom(fvcom_prefix)
    for suffix in ("_grd.dat", "_dep.dat", "_obc.dat"):
        assert (tmp_path / f"fvcom{suffix}").exists()
    dep_lines = (tmp_path / "fvcom_dep.dat").read_text().splitlines()
    assert dep_lines[0] == f"Node Number = {mesh.n_nodes}"
    for i in (0, len(dep_lines) - 2):
        tokens = dep_lines[i + 1].split()
        assert len(tokens) == 3
        assert float(tokens[2]) == pytest.approx(-mesh.z[i])
    grd_text = (tmp_path / "fvcom_grd.dat").read_text()
    assert grd_text.startswith(f"Node Number = {mesh.n_nodes}\nCell Number = {mesh.n_elements}\n")
    obc_lines = (tmp_path / "fvcom_obc.dat").read_text().splitlines()
    open_nodes = _unique_open_nodes(mesh)
    assert obc_lines[0] == f"OBC Node Number = {len(open_nodes)}"
    assert [int(line.split()[1]) for line in obc_lines[1:]] == [n + 1 for n in open_nodes]
    assert all(line.split()[2] == "1" for line in obc_lines[1:])
    fvcom = Mesh.read(fvcom_prefix, "fvcom")
    assert np.array_equal(fvcom.nodes, mesh.nodes)
    assert np.array_equal(fvcom.z, mesh.z)
    assert np.array_equal(fvcom.elements, mesh.elements)
    assert [ns.nodes.tolist() for ns in fvcom.open_nodestrings] == [open_nodes]
    elev_prefix = tmp_path / "fvcom_elev"
    mesh.write_fvcom(elev_prefix, positive_down=False)
    elev_tokens = (tmp_path / "fvcom_elev_dep.dat").read_text().splitlines()[1].split()
    assert float(elev_tokens[2]) == pytest.approx(mesh.z[0])

    # Triangle .node/.ele: one depth attribute + boundary markers.
    tri_prefix = tmp_path / "swan"
    mesh.write_triangle(tri_prefix)
    node_text = (tmp_path / "swan.node").read_text()
    ele_text = (tmp_path / "swan.ele").read_text()
    assert node_text.startswith(f"{mesh.n_nodes} 2 1 1\n")
    assert ele_text.startswith(f"{mesh.n_elements} 3 0\n")
    node_rows = node_text.splitlines()[1:]
    first = node_rows[0].split()
    assert len(first) == 5
    assert float(first[3]) == pytest.approx(-mesh.z[0])
    markers = {int(row.split()[4]) for row in node_rows}
    assert 1 in markers and 2 in markers and 0 in markers
    triangle = Mesh.read(tmp_path / "swan.node")
    assert np.array_equal(triangle.nodes, mesh.nodes)
    assert np.array_equal(triangle.z, mesh.z)
    assert np.array_equal(triangle.elements, mesh.elements)
    tri_open = [ns.nodes.tolist() for ns in triangle.open_nodestrings]
    assert tri_open == [ns.nodes.tolist() for ns in mesh.open_nodestrings]
    assert {ns.tag for ns in triangle.nodestrings} == {"open", "land"}
    elev_prefix = tmp_path / "swan_elev"
    mesh.write_triangle(elev_prefix, positive_down=False)
    elev_first = (tmp_path / "swan_elev.node").read_text().splitlines()[1].split()
    assert float(elev_first[3]) == pytest.approx(mesh.z[0])

    # WAVEWATCH III UGOBCFILE node lines.
    obc_path = tmp_path / "open.obc"
    mesh.write_ww3_obc(obc_path)
    obc = obc_path.read_text().splitlines()
    assert obc[0].startswith("$WAVEWATCH III")
    assert len(obc) - 1 == len(open_nodes)
    for i, line in enumerate(obc[1:], start=1):
        idx, ntags, tag, node = (int(v) for v in line.split())
        assert (idx, ntags, tag) == (i, 1, 2)
        assert node - 1 == open_nodes[i - 1]


def test_crs_to_lonlat_and_reproject(sunda_geodata: GeoData) -> None:
    mesh = _mesh(sunda_geodata, h0=1800.0)
    assert mesh.crs is not None
    ll = mesh.to_lonlat()
    assert ll.crs == "EPSG:4326"
    lon_min, lat_min, lon_max, lat_max = sunda_geodata.bbox_lonlat
    assert lon_min - 0.05 < ll.x.min() < lon_max + 0.05
    assert lat_min - 0.05 < ll.y.min() < lat_max + 0.05
    assert not np.allclose(mesh.nodes, ll.nodes)
    assert np.allclose(mesh.nodes, _mesh(sunda_geodata, h0=1800.0).nodes)

    roundtrip = ll.reproject(mesh.crs)
    assert np.allclose(roundtrip.nodes, mesh.nodes, atol=1e-6)
    assert np.array_equal(roundtrip.z, mesh.z)
    assert np.array_equal(roundtrip.elements, mesh.elements)
    same = ll.reproject("EPSG:4326")
    assert np.allclose(same.nodes, ll.nodes)

    utm = mesh.reproject("EPSG:32748")
    assert "32748" in str(utm.crs)
    assert np.allclose(utm.reproject("EPSG:4326").nodes, ll.nodes, atol=1e-7)

    planar = _mesh(_planar_geodata())
    assert planar.crs is None
    with pytest.raises(ValueError, match="CRS"):
        planar.to_lonlat()
    with pytest.raises(ValueError, match="CRS"):
        planar.reproject("EPSG:4326")


def _planar_geodata() -> GeoData:
    outer = np.array([[0.0, 0.0], [4000.0, 0.0], [4000.0, 4000.0], [0.0, 4000.0]])
    hole = np.array([[1500.0, 1500.0], [2500.0, 1500.0], [2500.0, 2500.0], [1500.0, 2500.0]])
    return GeoData.from_planar(
        [(outer, [hole])],
        elevation=np.full((9, 9), -20.0),
        elevation_bounds=(0.0, 0.0, 4000.0, 4000.0),
    )


def test_ugrid10_schema_and_bathymetry_signs(sunda_geodata: GeoData, tmp_path: Path) -> None:
    mesh = _mesh(sunda_geodata, h0=1800.0)
    path = tmp_path / "sunda_ugrid.nc"
    mesh.write_ugrid(path, positive_down=True, title="Sunda UGRID")
    with netCDF4.Dataset(path) as ds:
        assert ds.Conventions == "CF-1.8 UGRID-1.0"
        assert ds.mesh_topology == "mesh2d"
        assert ds.bathymetry_positive == "down"
        assert ds.title == "Sunda UGRID"
        for dim, size in [
            ("nMesh2_node", mesh.n_nodes),
            ("nMesh2_face", mesh.n_elements),
            ("nMaxMesh2_face_nodes", 3),
            ("nMaxMesh2_face_edges", 3),
            ("Two", 2),
        ]:
            assert len(ds.dimensions[dim]) == size
        n_edges = len(ds.dimensions["nMesh2_edge"])
        topo = ds.variables["mesh2d"]
        assert topo.cf_role == "mesh_topology"
        assert int(topo.topology_dimension) == 2
        assert topo.node_coordinates == "mesh2d_node_x mesh2d_node_y"
        assert topo.face_coordinates == "mesh2d_face_x mesh2d_face_y"
        assert topo.edge_coordinates == "mesh2d_edge_x mesh2d_edge_y"
        assert topo.face_node_connectivity == "mesh2d_face_nodes"
        assert topo.edge_node_connectivity == "mesh2d_edge_nodes"
        assert topo.face_edge_connectivity == "mesh2d_face_edges"
        assert topo.face_dimension == "nMesh2_face"
        assert topo.edge_dimension == "nMesh2_edge"
        assert topo.node_dimension == "nMesh2_node"
        assert int(topo.start_index) == 0
        assert topo.grid_mapping == "crs"

        face_nodes = ds.variables["mesh2d_face_nodes"]
        assert face_nodes.cf_role == "face_node_connectivity"
        assert int(face_nodes.start_index) == 0
        fn = face_nodes[:]
        assert np.array_equal(fn, mesh.elements)
        edge_nodes = ds.variables["mesh2d_edge_nodes"]
        assert edge_nodes.cf_role == "edge_node_connectivity"
        en = edge_nodes[:]
        assert en.shape == (n_edges, 2)
        assert en.min() >= 0 and en.max() < mesh.n_nodes
        face_edges_var = ds.variables["mesh2d_face_edges"]
        assert face_edges_var.cf_role == "face_edge_connectivity"
        fe = face_edges_var[:]
        assert fe.shape == (mesh.n_elements, 3)
        assert fe.min() >= 0 and fe.max() < n_edges
        # Face-edge connectivity matches face-node edges.
        for fi in range(min(mesh.n_elements, 25)):
            tri = fn[fi]
            expected = {
                tuple(sorted((int(tri[0]), int(tri[1])))),
                tuple(sorted((int(tri[1]), int(tri[2])))),
                tuple(sorted((int(tri[2]), int(tri[0])))),
            }
            found = {tuple(sorted((int(en[e, 0]), int(en[e, 1])))) for e in fe[fi]}
            assert found == expected
        # Edge-node table is unique.
        edge_keys = [tuple(sorted((int(a), int(b)))) for a, b in en]
        assert len(set(edge_keys)) == n_edges

        assert np.allclose(ds.variables["mesh2d_node_x"][:], mesh.x)
        assert np.allclose(ds.variables["mesh2d_node_y"][:], mesh.y)
        assert np.allclose(ds.variables["mesh2d_depth"][:], -mesh.z)
        assert np.allclose(ds.variables["mesh2d_bed_elevation"][:], mesh.z)
        assert np.allclose(ds.variables["mesh2d_bathymetry"][:], -mesh.z)
        depth = ds.variables["mesh2d_depth"]
        assert depth.positive == "down"
        assert depth.units == "m"
        assert depth.standard_name == "sea_floor_depth_below_geoid"
        bed = ds.variables["mesh2d_bed_elevation"]
        assert bed.positive == "up"
        assert bed.standard_name == "altitude"
        bathy = ds.variables["mesh2d_bathymetry"]
        assert bathy.positive == "down"
        assert bathy.grid_mapping == "crs"
        for name in ("mesh2d_face_x", "mesh2d_face_y", "mesh2d_edge_x", "mesh2d_edge_y"):
            assert name in ds.variables
        assert ds.variables["mesh2d_node_x"].units == "m"
        assert ds.variables["mesh2d_node_x"].standard_name == "projection_x_coordinate"
        crs = ds.variables["crs"]
        assert crs.grid_mapping_name in {"stereographic", "polar_stereographic"}
        assert len(crs.crs_wkt) > 20
        assert "Stereographic" in crs.crs_wkt or "stere" in crs.crs_wkt.lower()

    with xr.open_dataset(path) as ds:
        assert ds.attrs["Conventions"] == "CF-1.8 UGRID-1.0"
        assert ds["mesh2d_depth"].attrs["positive"] == "down"
        assert ds["mesh2d_depth"].shape == (mesh.n_nodes,)
        assert ds["mesh2d"].attrs["cf_role"] == "mesh_topology"
        assert ds["mesh2d_face_nodes"].shape == (mesh.n_elements, 3)

    # Geographic coordinates + positive-up bathymetry selection.
    ll = mesh.to_lonlat()
    geo_path = tmp_path / "sunda_ll_ugrid.nc"
    ll.write_ugrid(geo_path, positive_down=False, title="Sunda lonlat")
    with netCDF4.Dataset(geo_path) as ds:
        assert ds.bathymetry_positive == "up"
        assert ds.variables["mesh2d_node_x"].units == "degrees_east"
        assert ds.variables["mesh2d_node_x"].standard_name == "longitude"
        assert ds.variables["mesh2d_node_y"].units == "degrees_north"
        assert ds.variables["mesh2d_node_y"].standard_name == "latitude"
        assert np.allclose(ds.variables["mesh2d_bathymetry"][:], ll.z)
        assert ds.variables["mesh2d_bathymetry"].positive == "up"
        assert ds.variables["mesh2d_bathymetry"].standard_name == "altitude"
        assert np.allclose(ds.variables["mesh2d_depth"][:], -ll.z)
        crs = ds.variables["crs"]
        assert crs.grid_mapping_name == "latitude_longitude"
        assert crs.epsg_code == "EPSG:4326"

    # Deterministic output for identical inputs.
    geo_path_2 = tmp_path / "sunda_ll_ugrid_2.nc"
    ll.write_ugrid(geo_path_2, positive_down=False, title="Sunda lonlat")
    assert geo_path.read_bytes() == geo_path_2.read_bytes()
    assert_mesh_invariants(ll, min_angle_deg=10.0, median_angle_deg=30.0)


def test_rx0_cfl_diagnostics_and_bathymetry_smoothing(annulus_geodata: GeoData) -> None:
    mesh = _mesh(annulus_geodata)
    q = mesh.quality()
    assert 0.0 <= q["rx0"] <= 1.0
    assert q["rx0"] == q["rx0_max"]
    assert q["rx0_mean"] <= q["rx0"] + 1e-12
    assert np.isfinite(q["cfl_dt"]) and q["cfl_dt"] > 0.0

    smoothed = mesh.copy()
    report = smoothed.smooth_bathymetry(max_rx0=0.2, max_iter=2000)
    assert report["converged"], report
    assert report["final_rx0"] <= 0.2 + 1e-8, report
    assert np.isclose(report["initial_rx0"], q["rx0"])
    q_after = smoothed.quality()
    assert q_after["rx0"] <= 0.2 + 1e-8, q_after
    assert np.isfinite(q_after["cfl_dt"]) and q_after["cfl_dt"] > 0.0
    assert np.array_equal(smoothed.nodes, mesh.nodes)
    assert np.array_equal(smoothed.elements, mesh.elements)
    assert [ns.nodes.tolist() for ns in smoothed.nodestrings] == [
        ns.nodes.tolist() for ns in mesh.nodestrings
    ]
    assert np.isfinite(smoothed.z).all()
    assert (smoothed.z < 0.0).all()
    assert smoothed.validate().valid

    # Deterministic result.
    again = mesh.copy()
    report2 = again.smooth_bathymetry(0.2, 2000)
    assert np.array_equal(again.z, smoothed.z)
    assert report2 == report

    # Boundary-preserving mode leaves boundary node depths fixed.
    fixed = mesh.copy()
    boundary_nodes = {int(v) for ns in fixed.nodestrings for v in ns.nodes.tolist()}
    before = fixed.z.copy()
    fixed.smooth_bathymetry(max_rx0=0.8, max_iter=20, preserve_boundary=True)
    for node in boundary_nodes:
        assert fixed.z[node] == before[node]
    assert fixed.validate().valid
    with pytest.raises(ValueError):
        mesh.copy().smooth_bathymetry(max_rx0=1.0)
