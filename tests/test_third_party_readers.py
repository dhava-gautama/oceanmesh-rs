"""Validate exported meshes with independent third-party readers and parsers.

* CF/UGRID 1.0 NetCDF: parsed and topology-checked with ``xugrid`` and, when
  installed, ``uxarray``.
* Gmsh 2.2 ``.msh``: read with ``meshio`` (points, cells, physical tags).
* MIKE 21 ``.mesh``: parsed by ``mikeio.Mesh`` and checked independently.
* SMS ``.2dm``, ADCIRC ``fort.14``, SCHISM ``.gr3``, and FVCOM: strict
  standalone format parsers check counts, indices, boundaries, and topology.
* Triangle and WW3 ``.obc``: independent format/index/sign assertions.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from oceanmesh_rs import EdgeFx, GeoData, Mesh, MeshGen


@pytest.fixture(scope="module")
def mesh(sunda_geodata: GeoData) -> Mesh:
    edgefx = EdgeFx(sunda_geodata, h0=2000.0, max_el=5000.0, dis=0.12, wl=60.0, grade=0.2)
    return MeshGen(sunda_geodata, edgefx, max_iter=10, seed=5, max_points=80_000).generate()


def _unique_edges(elements: np.ndarray) -> np.ndarray:
    e = elements.astype(np.int64)
    edges = np.vstack([e[:, [0, 1]], e[:, [1, 2]], e[:, [2, 0]]])
    edges.sort(axis=1)
    return np.unique(edges, axis=0)


def _lexsorted_rows(rows: np.ndarray) -> np.ndarray:
    return rows[np.lexsort((rows[:, 1], rows[:, 0]))]


def _boundary_edge_set(mesh: Mesh) -> set[tuple[int, int]]:
    edges = np.asarray(mesh.boundary_edges, dtype=np.int64)
    return {(min(int(a), int(b)), max(int(a), int(b))) for a, b in edges}


def _nodestring_segment_count(mesh: Mesh, tag: str | None = None) -> int:
    boundary = _boundary_edge_set(mesh)
    total = 0
    for ns in mesh.nodestrings:
        if tag is not None and ns.tag != tag:
            continue
        nodes = [int(v) for v in ns.nodes]
        if len(nodes) < 2:
            continue
        first, last = min(nodes[0], nodes[-1]), max(nodes[0], nodes[-1])
        closed = len(nodes) >= 3 and (first, last) in boundary
        total += len(nodes) if closed else len(nodes) - 1
    return total


def _unique_open_nodes(mesh: Mesh) -> list[int]:
    seen: set[int] = set()
    out: list[int] = []
    for ns in mesh.nodestrings:
        if ns.tag != "open":
            continue
        for node in ns.nodes.tolist():
            if node not in seen:
                seen.add(node)
                out.append(int(node))
    return out


def _assert_close(actual: float, expected: float) -> None:
    assert float(actual) == pytest.approx(float(expected), rel=1e-9, abs=1e-7)


def test_mike21_projected_southern_utm(mesh: Mesh, tmp_path: Path) -> None:
    mikeio = pytest.importorskip("mikeio")
    southern = mesh.reproject("EPSG:32748")
    path = tmp_path / "sunda_48s.mesh"
    southern.write_mike21(path)

    header = path.read_text().splitlines()[0]
    assert header.startswith(f"100079 1000 {southern.n_nodes} PROJCS[")
    assert "WGS_1984_UTM_Zone_48S" in header
    assert "False_Northing" in header
    assert "10000000" in header

    dhi = mikeio.Mesh(path)
    assert "48S" in dhi.geometry.projection_string
    assert "10000000" in dhi.geometry.projection_string
    assert not dhi.geometry.is_geo
    assert not dhi.geometry.is_local_coordinates
    assert dhi.n_nodes == southern.n_nodes
    assert dhi.n_elements == southern.n_elements
    assert np.allclose(dhi.node_coordinates[:, :2], southern.nodes)
    assert np.allclose(dhi.node_coordinates[:, 2], southern.z)
    assert np.array_equal(dhi.element_table, southern.elements)

    northern = mesh.reproject("EPSG:32648")
    northern_path = tmp_path / "sunda_48n.mesh"
    northern.write_mike21(northern_path)
    assert northern_path.read_text().splitlines()[0] == (f"100079 1000 {northern.n_nodes} UTM-48")

    geographic = mesh.to_lonlat()
    geographic_path = tmp_path / "sunda_lonlat.mesh"
    geographic.write_mike21(geographic_path)
    assert geographic_path.read_text().splitlines()[0] == (
        f"100079 1000 {geographic.n_nodes} LONG/LAT"
    )

    for invalid_crs in (None, "", "not a CRS"):
        geographic.crs = invalid_crs
        fallback_path = tmp_path / "sunda_unknown.mesh"
        geographic.write_mike21(fallback_path)
        assert fallback_path.read_text().splitlines()[0] == (
            f"100079 1000 {geographic.n_nodes} NON-UTM"
        )


def test_ugrid_read_by_xugrid(mesh: Mesh, tmp_path: Path) -> None:
    xugrid = pytest.importorskip("xugrid")
    ll = mesh.to_lonlat()
    path = tmp_path / "sunda_ugrid.nc"
    ll.write_ugrid(path, positive_down=True, title="Third-party UGRID check")

    ds = xugrid.open_dataset(path)
    grid = ds.ugrid.grid

    assert grid.n_node == ll.n_nodes
    assert grid.n_face == ll.n_elements
    expected_edges = _unique_edges(ll.elements)
    assert grid.n_edge == len(expected_edges)
    assert np.array_equal(grid.face_node_connectivity, ll.elements)
    assert np.array_equal(grid.node_x, ll.x)
    assert np.array_equal(grid.node_y, ll.y)
    assert np.array_equal(np.asarray(ds["mesh2d_node_x"]), ll.x)
    assert np.array_equal(np.asarray(ds["mesh2d_node_y"]), ll.y)

    en = np.asarray(grid.edge_node_connectivity, dtype=np.int64)
    assert np.array_equal(_lexsorted_rows(en), expected_edges)
    assert en.min() >= 0 and en.max() < ll.n_nodes

    # Topology validated by xugrid: positive face areas and exact boundary.
    areas = np.asarray(grid.area)
    assert np.all(np.isfinite(areas)) and np.all(areas > 0.0)
    assert len(grid.exterior_edges) == len(ll.boundary_edges)
    assert grid.is_geographic is True
    assert grid.crs is not None
    assert "WGS 84" in str(grid.crs)

    # CF/UGRID metadata and bathymetry sign conventions.
    assert ds.attrs["Conventions"] == "CF-1.8 UGRID-1.0"
    assert ds.attrs["mesh_topology"] == "mesh2d"
    assert ds.attrs["bathymetry_positive"] == "down"
    assert grid.attrs["cf_role"] == "mesh_topology"
    assert int(grid.attrs["topology_dimension"]) == 2
    assert int(grid.attrs["start_index"]) == 0
    assert grid.attrs["grid_mapping"] == "crs"
    assert np.allclose(ds["mesh2d_depth"].values, -ll.z)
    assert np.allclose(ds["mesh2d_bed_elevation"].values, ll.z)
    assert np.allclose(ds["mesh2d_bathymetry"].values, -ll.z)
    assert ds["mesh2d_depth"].attrs["positive"] == "down"
    assert ds["mesh2d_bed_elevation"].attrs["positive"] == "up"
    assert ds["mesh2d_depth"].attrs["units"] == "m"


def test_ugrid_read_by_uxarray(mesh: Mesh, tmp_path: Path) -> None:
    uxarray = pytest.importorskip("uxarray")
    ll = mesh.to_lonlat()
    path = tmp_path / "sunda_uxarray.nc"
    ll.write_ugrid(path, positive_down=True)

    grid = uxarray.open_grid(path)
    assert grid.n_node == ll.n_nodes
    assert grid.n_face == ll.n_elements
    expected_edges = _unique_edges(ll.elements)
    assert grid.n_edge == len(expected_edges)
    assert np.allclose(grid.node_lon.values, ll.x)
    assert np.allclose(grid.node_lat.values, ll.y)
    assert np.array_equal(grid.face_node_connectivity.values, ll.elements)
    face_areas = np.asarray(grid.compute_face_areas(), dtype=np.float64)
    assert np.all(np.isfinite(face_areas)) and np.all(face_areas > 0.0)


def test_gmsh_read_by_meshio(mesh: Mesh, tmp_path: Path) -> None:
    meshio = pytest.importorskip("meshio")
    ll = mesh.to_lonlat()
    path = tmp_path / "sunda.msh"
    ll.write_msh(path)

    out = meshio.read(path)
    assert out.points.shape == (ll.n_nodes, 3)
    assert np.allclose(out.points[:, 0], ll.x)
    assert np.allclose(out.points[:, 1], ll.y)
    assert np.allclose(out.points[:, 2], ll.z)

    blocks = {cell.type: cell.data for cell in out.cells}
    assert "triangle" in blocks and "line" in blocks
    triangles = blocks["triangle"].astype(np.int64)
    lines = blocks["line"].astype(np.int64)
    assert triangles.shape == (ll.n_elements, 3)
    assert lines.shape == (len(ll.boundary_edges), 2)

    expected_triangles = {tuple(int(v) for v in row) for row in ll.elements}
    assert {tuple(int(v) for v in row) for row in triangles} == expected_triangles
    expected_edges = _boundary_edge_set(ll)
    assert {(min(int(a), int(b)), max(int(a), int(b))) for a, b in lines} == expected_edges

    field_data = out.field_data
    assert int(field_data["ocean"][0]) == 1
    assert int(field_data["land_boundary"][0]) == 1
    assert int(field_data["open_boundary"][0]) == 2

    physical = out.cell_data["gmsh:physical"]
    by_type: dict[str, np.ndarray] = {}
    for cell, tags in zip(out.cells, physical, strict=True):
        by_type[cell.type] = np.asarray(tags)
    assert set(np.unique(by_type["triangle"]).tolist()) == {1}
    line_tags = by_type["line"]
    assert set(np.unique(line_tags).tolist()) == {1, 2}
    assert int(np.sum(line_tags == 1)) == _nodestring_segment_count(ll, "land")
    assert int(np.sum(line_tags == 2)) == _nodestring_segment_count(ll, "open")


def _parse_2dm(
    text: str,
) -> tuple[
    dict[int, tuple[float, float, float]], list[tuple[int, int, int]], list[tuple[int, list[int]]]
]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    assert lines[0] == "MESH2D"
    nodes: dict[int, tuple[float, float, float]] = {}
    triangles: list[tuple[int, int, int]] = []
    nodestrings: list[tuple[int, list[int]]] = []
    for line in lines[1:]:
        tokens = line.split()
        key = tokens[0].upper()
        if key == "ND":
            assert len(tokens) == 5
            node_id = int(tokens[1])
            assert node_id == len(nodes) + 1
            nodes[node_id] = (float(tokens[2]), float(tokens[3]), float(tokens[4]))
        elif key == "E3T":
            assert len(tokens) >= 6
            assert int(tokens[1]) == len(triangles) + 1
            triangles.append((int(tokens[2]), int(tokens[3]), int(tokens[4])))
        elif key == "NS":
            values = [int(v) for v in tokens[1:]]
            assert len(values) >= 3
            terminal = next(i for i, v in enumerate(values) if v < 0)
            ids = values[: terminal + 1]
            assert all(v > 0 for v in ids[:-1])
            assert values[terminal + 1 :] in ([1], [2])
            nodestrings.append((values[-1], ids))
        else:
            raise AssertionError(f"unexpected .2dm record: {line}")
    return nodes, triangles, nodestrings


def test_sms_2dm_strict_independent_parser(mesh: Mesh, tmp_path: Path) -> None:
    ll = mesh.to_lonlat()
    path = tmp_path / "sunda.2dm"
    ll.write_2dm(path)
    nodes, triangles, nodestrings = _parse_2dm(path.read_text())

    assert len(nodes) == ll.n_nodes
    assert len(triangles) == ll.n_elements
    for i in range(ll.n_nodes):
        x, y, z = nodes[i + 1]
        _assert_close(x, ll.x[i])
        _assert_close(y, ll.y[i])
        _assert_close(z, ll.z[i])
    assert np.array_equal(np.asarray(triangles, dtype=np.int64) - 1, ll.elements)
    assert min(min(t) for t in triangles) >= 1
    assert max(max(t) for t in triangles) <= ll.n_nodes

    # 2-manifold check performed independently on the parsed connectivity.
    edges: dict[tuple[int, int], int] = {}
    for tri in triangles:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            key = (min(a, b), max(a, b))
            edges[key] = edges.get(key, 0) + 1
    assert max(edges.values()) <= 2
    assert sum(1 for count in edges.values() if count == 1) == len(ll.boundary_edges)

    valid = [ns for ns in ll.nodestrings if len(ns.nodes) >= 2]
    assert len(nodestrings) == len(valid)
    for (_, ids), ns in zip(nodestrings, valid, strict=True):
        assert ids[-1] < 0 and all(v > 0 for v in ids[:-1])
        assert [abs(v) - 1 for v in ids] == ns.nodes.tolist()


def test_adcirc_schism_fvcom_mike_triangle_ww3_contracts(mesh: Mesh, tmp_path: Path) -> None:
    ll = mesh.to_lonlat()
    valid_ns = [ns for ns in ll.nodestrings if len(ns.nodes) >= 2]
    open_ns = [ns for ns in valid_ns if ns.tag == "open"]
    land_ns = [ns for ns in valid_ns if ns.tag == "land"]
    open_nodes = _unique_open_nodes(ll)

    # ------------------------------------------------------------ ADCIRC fort.14
    fort14 = tmp_path / "sunda.fort.14"
    ll.write_fort14(fort14)
    lines = fort14.read_text().splitlines()
    assert lines[0] == ll.title
    ne, np_ = (int(v) for v in lines[1].split()[:2])
    assert (ne, np_) == (ll.n_elements, ll.n_nodes)
    cursor = 2
    for i in range(np_):
        tokens = lines[cursor + i].split()
        assert len(tokens) == 4
        assert int(tokens[0]) == i + 1
        _assert_close(float(tokens[1]), ll.x[i])
        _assert_close(float(tokens[2]), ll.y[i])
        _assert_close(float(tokens[3]), -ll.z[i])
    cursor += np_
    for i in range(ne):
        tokens = lines[cursor + i].split()
        assert len(tokens) == 5
        assert int(tokens[0]) == i + 1
        assert int(tokens[1]) == 3
        assert [int(v) - 1 for v in tokens[2:5]] == ll.elements[i].tolist()
    cursor += ne
    assert lines[cursor].startswith(f"{len(open_ns)} = Number of open boundaries")
    assert lines[cursor + 1].startswith(
        f"{sum(len(ns.nodes) for ns in open_ns)} = Total number of open boundary nodes"
    )
    cursor += 2
    for i, ns in enumerate(open_ns):
        assert lines[cursor].startswith(
            f"{len(ns.nodes)} = Number of nodes for open boundary {i + 1}"
        )
        cursor += 1
        ids = [int(lines[cursor + k]) - 1 for k in range(len(ns.nodes))]
        assert ids == ns.nodes.tolist()
        cursor += len(ns.nodes)
    assert lines[cursor].startswith(f"{len(land_ns)} = Number of land boundaries")
    assert lines[cursor + 1].startswith(
        f"{sum(len(ns.nodes) for ns in land_ns)} = Total number of land boundary nodes"
    )
    cursor += 2
    for ns in land_ns:
        count, ibtype = map(int, lines[cursor].split("=", 1)[0].split())
        assert count == len(ns.nodes) and ibtype in (0, 1)
        ring = ns.nodes.astype(int)
        closed = len(ring) >= 3 and tuple(
            sorted((int(ring[0]), int(ring[-1])))
        ) in _boundary_edge_set(ll)
        signed_area = sum(
            ll.x[int(ring[k])] * ll.y[int(ring[(k + 1) % len(ring)])]
            - ll.x[int(ring[(k + 1) % len(ring)])] * ll.y[int(ring[k])]
            for k in range(len(ring))
        )
        assert ibtype == (1 if closed and signed_area < 0 else 0)
        cursor += 1
        ids = [int(lines[cursor + k]) - 1 for k in range(len(ns.nodes))]
        assert ids == ns.nodes.tolist()
        cursor += len(ns.nodes)
    assert cursor == len(lines)

    # --------------------------------------------------------------- SCHISM .gr3
    gr3 = tmp_path / "sunda.gr3"
    ll.write_gr3(gr3)
    gr3_lines = gr3.read_text().splitlines()
    assert gr3_lines[: 2 + ll.n_nodes + ll.n_elements] == lines[: 2 + ll.n_nodes + ll.n_elements]
    cursor = 2 + ll.n_nodes + ll.n_elements
    assert int(gr3_lines[cursor].split()[0]) == len(open_ns)  # NOPE
    assert int(gr3_lines[cursor + 1].split()[0]) == sum(len(ns.nodes) for ns in open_ns)  # NETA
    cursor += 2
    for ns in open_ns:
        assert int(gr3_lines[cursor].split()[0]) == len(ns.nodes)
        cursor += 1
        assert [int(v) - 1 for v in gr3_lines[cursor : cursor + len(ns.nodes)]] == ns.nodes.tolist()
        cursor += len(ns.nodes)
    assert int(gr3_lines[cursor].split()[0]) == len(land_ns)  # NBOU
    assert int(gr3_lines[cursor + 1].split()[0]) == sum(len(ns.nodes) for ns in land_ns)  # NVEL
    cursor += 2
    for ns in land_ns:
        count, ibtype = map(int, gr3_lines[cursor].split("=", 1)[0].split())
        assert count == len(ns.nodes) and ibtype in (0, 1)
        cursor += 1
        assert [int(v) - 1 for v in gr3_lines[cursor : cursor + count]] == ns.nodes.tolist()
        cursor += count
    assert cursor == len(gr3_lines)

    # ------------------------------------------------------------------ FVCOM
    fvcom_prefix = tmp_path / "sunda_fvcom"
    ll.write_fvcom(fvcom_prefix)
    grd = (tmp_path / "sunda_fvcom_grd.dat").read_text().splitlines()
    assert grd[0] == f"Node Number = {ll.n_nodes}"
    assert grd[1] == f"Cell Number = {ll.n_elements}"
    assert len(grd) == 2 + ll.n_elements + ll.n_nodes
    for i in range(ll.n_elements):
        tokens = grd[2 + i].split()
        assert len(tokens) == 5 and int(tokens[0]) == i + 1
        assert [int(v) - 1 for v in tokens[1:4]] == ll.elements[i].tolist()
        assert int(tokens[4]) == 1
    for i in range(ll.n_nodes):
        tokens = grd[2 + ll.n_elements + i].split()
        assert len(tokens) == 4 and int(tokens[0]) == i + 1
        _assert_close(float(tokens[1]), ll.x[i])
        _assert_close(float(tokens[2]), ll.y[i])
        _assert_close(float(tokens[3]), -ll.z[i])
    dep = (tmp_path / "sunda_fvcom_dep.dat").read_text().splitlines()
    assert dep[0] == f"Node Number = {ll.n_nodes}"
    for i in range(ll.n_nodes):
        tokens = dep[1 + i].split()
        _assert_close(float(tokens[0]), ll.x[i])
        _assert_close(float(tokens[1]), ll.y[i])
        _assert_close(float(tokens[2]), -ll.z[i])
    obc = (tmp_path / "sunda_fvcom_obc.dat").read_text().splitlines()
    assert obc[0] == f"OBC Node Number = {len(open_nodes)}"
    for i, line in enumerate(obc[1:], start=1):
        tokens = line.split()
        assert int(tokens[0]) == i
        assert int(tokens[1]) - 1 == open_nodes[i - 1]
        assert tokens[2] == "1"

    # ---------------------------------------------------------------- MIKE 21
    mike = tmp_path / "sunda.mesh"
    ll.write_mike21(mike)
    rows = [line.split() for line in mike.read_text().splitlines()]
    assert rows[0] == ["100079", "1000", str(ll.n_nodes), "LONG/LAT"]
    assert len(rows) == ll.n_nodes + ll.n_elements + 2
    expected_codes = np.zeros(ll.n_nodes, dtype=int)
    for ns in land_ns:
        expected_codes[ns.nodes] = 1
    for code, ns in enumerate(open_ns, start=2):
        expected_codes[ns.nodes] = code
    for i, row in enumerate(rows[1 : 1 + ll.n_nodes]):
        assert len(row) == 5 and int(row[0]) == i + 1
        _assert_close(float(row[1]), ll.x[i])
        _assert_close(float(row[2]), ll.y[i])
        _assert_close(float(row[3]), ll.z[i])
        assert int(row[4]) == expected_codes[i]
    assert rows[ll.n_nodes + 1] == [str(ll.n_elements), "3", "21"]
    for i, row in enumerate(rows[ll.n_nodes + 2 :]):
        assert len(row) == 4 and int(row[0]) == i + 1
        assert [int(v) - 1 for v in row[1:]] == ll.elements[i].tolist()
    import mikeio

    dhi = mikeio.Mesh(mike)
    assert dhi.n_nodes == ll.n_nodes
    assert dhi.n_elements == ll.n_elements
    assert np.allclose(dhi.node_coordinates[:, :2], ll.nodes)
    assert np.allclose(dhi.node_coordinates[:, 2], ll.z)
    assert np.array_equal(dhi.codes, expected_codes)

    # --------------------------------------------------------------- Triangle
    tri_prefix = tmp_path / "sunda_swan"
    ll.write_triangle(tri_prefix)
    node_lines = (tmp_path / "sunda_swan.node").read_text().splitlines()
    ele_lines = (tmp_path / "sunda_swan.ele").read_text().splitlines()
    assert node_lines[0] == f"{ll.n_nodes} 2 1 1"
    assert ele_lines[0] == f"{ll.n_elements} 3 0"
    open_set = set(open_nodes)
    land_set = {int(node) for ns in land_ns for node in ns.nodes.tolist()}
    for i, line in enumerate(node_lines[1:]):
        tokens = line.split()
        assert len(tokens) == 5
        assert int(tokens[0]) == i + 1
        _assert_close(float(tokens[1]), ll.x[i])
        _assert_close(float(tokens[2]), ll.y[i])
        _assert_close(float(tokens[3]), -ll.z[i])
        marker = int(tokens[4])
        expected_marker = 1 if i in open_set else (2 if i in land_set else 0)
        assert marker == expected_marker
    for i, line in enumerate(ele_lines[1:]):
        tokens = line.split()
        assert len(tokens) == 4
        assert int(tokens[0]) == i + 1
        assert [int(v) - 1 for v in tokens[1:4]] == ll.elements[i].tolist()

    # -------------------------------------------------------------------- WW3
    obc_path = tmp_path / "sunda.obc"
    ll.write_ww3_obc(obc_path)
    ww3 = obc_path.read_text().splitlines()
    assert ww3[0].startswith("$WAVEWATCH III")
    assert len(ww3) - 1 == len(open_nodes)
    for i, line in enumerate(ww3[1:], start=1):
        tokens = [int(v) for v in line.split()]
        assert tokens[0] == i
        assert tokens[1] == 1
        assert tokens[2] == 2
        assert tokens[3] - 1 == open_nodes[i - 1]


def _parse_swan_rows(text: str) -> list[list[str]]:
    return [
        line.split()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith(("!", "#"))
    ]


def test_swan_boundary_export_contract(mesh: Mesh, tmp_path: Path) -> None:
    path = tmp_path / "sunda_open.swan"
    mesh.write_swan_boundary(path)
    rows = _parse_swan_rows(path.read_text())
    open_ns = [ns for ns in mesh.nodestrings if ns.tag == "open" and len(ns.nodes) >= 2]
    assert len(rows) == len(open_ns)
    for row, ns in zip(rows, open_ns, strict=True):
        assert len(row) == 5
        first = mesh.nodes[int(ns.nodes[0])]
        last = mesh.nodes[int(ns.nodes[-1])]
        _assert_close(float(row[0]), first[0])
        _assert_close(float(row[1]), first[1])
        _assert_close(float(row[2]), last[0])
        _assert_close(float(row[3]), last[1])
        assert int(row[4]) == len(ns.nodes)
