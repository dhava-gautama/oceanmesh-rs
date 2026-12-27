from __future__ import annotations

import json

import numpy as np
import pytest
from oceanmesh_rs import ConstraintLine, EdgeFx, GeoData, MeshGen, RefinementZone

from .helpers import assert_mesh_invariants, assert_meshes_equal, signed_areas


def _rect(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)


def _max_grid_gradient(edgefx: EdgeFx) -> float:
    vals = edgefx.values
    gx = np.abs(np.diff(vals, axis=1)) / np.diff(edgefx.x)[None, :]
    gy = np.abs(np.diff(vals, axis=0)) / np.diff(edgefx.y)[:, None]
    return float(max(gx.max(), gy.max()))


def _edge_lengths(mesh) -> tuple[np.ndarray, np.ndarray]:
    nodes = mesh.nodes
    elems = mesh.elements.astype(np.int64)
    pairs = np.vstack([elems[:, [0, 1]], elems[:, [1, 2]], elems[:, [2, 0]]])
    pairs = np.unique(np.sort(pairs, axis=1), axis=0)
    a = nodes[pairs[:, 0]]
    b = nodes[pairs[:, 1]]
    mids = 0.5 * (a + b)
    lengths = np.linalg.norm(b - a, axis=1)
    return mids, lengths


def test_refinement_polygon_and_polyline_targets_and_gradient_limit() -> None:
    geodata = GeoData.from_planar([(_rect(0.0, 0.0, 12_000.0, 10_000.0), [])])
    polygon = np.array(
        [[3000, 3000], [3000, 7000], [7000, 7000], [7000, 3000], [3000, 3000]], dtype=float
    )
    channel = np.array([[9000, 1500], [9000, 8500]], dtype=float)
    edgefx = EdgeFx(
        geodata,
        h0=500.0,
        max_el=1500.0,
        grade=0.2,
        grid_spacing=100.0,
        refinements=[
            RefinementZone(polygon, 120.0, 600.0, kind="polygon", tag="port"),
            RefinementZone(channel, 80.0, 400.0, kind="polyline", tag="channel"),
        ],
    )
    assert edgefx.component_names == ["refine"]
    assert edgefx.params["refinements"] == 2
    assert edgefx.stats()["min"] == pytest.approx(80.0)
    assert edgefx.stats()["max"] == pytest.approx(500.0)
    assert edgefx.sample(np.array([5000.0, 5000.0])) == pytest.approx(120.0)
    assert edgefx.sample(np.array([9000.0, 5000.0])) == pytest.approx(80.0)
    assert edgefx.sample(np.array([5000.0, 200.0])) == pytest.approx(500.0)
    assert edgefx.sample(np.array([11_500.0, 9500.0])) == pytest.approx(500.0)
    assert _max_grid_gradient(edgefx) <= 0.2 + 1e-7
    # Planar domains have unit scale factor.
    assert np.allclose(edgefx.scale_factor_values, 1.0)
    assert edgefx.scale_factor(np.array([123.0, 456.0])) == pytest.approx(1.0)


def test_refinement_accepts_shapely_geojson_and_dicts() -> None:
    pytest.importorskip("shapely")
    from shapely.geometry import LineString, Polygon

    geodata = GeoData.from_planar([(_rect(0.0, 0.0, 12_000.0, 10_000.0), [])])
    poly_coords = [[3000, 3000], [3000, 7000], [7000, 7000], [7000, 3000], [3000, 3000]]
    line_coords = [[9000, 1500], [9000, 8500]]
    shapely_ef = EdgeFx(
        geodata,
        h0=500.0,
        max_el=1500.0,
        grade=0.2,
        grid_spacing=200.0,
        refinements=[
            RefinementZone(Polygon(poly_coords), 120.0, 600.0),
            RefinementZone(LineString(line_coords), 80.0, 400.0),
        ],
    )
    geojson_poly = {"type": "Polygon", "coordinates": [poly_coords]}
    geojson_line = json.dumps({"type": "LineString", "coordinates": line_coords})
    geojson_ef = EdgeFx(
        geodata,
        h0=500.0,
        max_el=1500.0,
        grade=0.2,
        grid_spacing=200.0,
        refinements=[
            {"geometry": geojson_poly, "h_target": 120.0, "buffer": 600.0},
            {"geometry": geojson_line, "h_target": 80.0, "buffer": 400.0},
        ],
    )
    assert np.allclose(shapely_ef.values, geojson_ef.values)
    assert shapely_ef.stats()["min"] == pytest.approx(80.0)
    assert _max_grid_gradient(shapely_ef) <= 0.2 + 1e-7

    with pytest.raises(ValueError, match="h_target"):
        RefinementZone(Polygon(poly_coords), 0.0)
    with pytest.raises(ValueError, match="buffer"):
        RefinementZone(Polygon(poly_coords), 100.0, -1.0)
    with pytest.raises(ValueError, match="kind"):
        RefinementZone(Polygon(poly_coords), 100.0, kind="invalid")
    with pytest.raises(ValueError, match="polyline"):
        EdgeFx(
            geodata,
            h0=500.0,
            refinements=[RefinementZone(Polygon(poly_coords), 100.0, kind="polyline")],
        )
    with pytest.raises(ValueError, match="unknown refinement keys"):
        EdgeFx(geodata, h0=500.0, refinements=[{"geometry": poly_coords, "h_target": 100, "x": 1}])


def test_refined_mesh_edge_lengths_in_polygon_and_corridor() -> None:
    geodata = GeoData.from_planar([(_rect(0.0, 0.0, 12_000.0, 10_000.0), [])])
    polygon = np.array(
        [[3000, 3000], [3000, 7000], [7000, 7000], [7000, 3000], [3000, 3000]], dtype=float
    )
    channel = np.array([[9000, 1500], [9000, 8500]], dtype=float)
    edgefx = EdgeFx(
        geodata,
        h0=500.0,
        max_el=1500.0,
        grade=0.2,
        grid_spacing=100.0,
        refinements=[
            RefinementZone(polygon, 120.0, 600.0, kind="polygon"),
            RefinementZone(channel, 80.0, 400.0, kind="polyline"),
        ],
    )
    mesh = MeshGen(geodata, edgefx, max_iter=10, seed=42, max_points=200_000).generate()
    assert_mesh_invariants(mesh, min_angle_deg=8.0, median_angle_deg=30.0)
    mids, lengths = _edge_lengths(mesh)
    port_sel = (
        (mids[:, 0] > 3500.0)
        & (mids[:, 0] < 6500.0)
        & (mids[:, 1] > 3500.0)
        & (mids[:, 1] < 5500.0)
    )
    corridor_sel = (
        (np.abs(mids[:, 0] - 9000.0) < 60.0) & (mids[:, 1] > 1500.0) & (mids[:, 1] < 8500.0)
    )
    far_sel = (mids[:, 0] > 10_500.0) & (mids[:, 1] > 8500.0)
    assert port_sel.sum() > 100 and corridor_sel.sum() > 50 and far_sel.sum() > 10
    assert np.median(lengths[port_sel]) < 1.35 * 120.0
    assert np.median(lengths[corridor_sel]) < 1.5 * 80.0
    assert np.median(lengths[far_sel]) > 2.0 * 80.0
    # Determinism with refinement zones.
    again = MeshGen(geodata, edgefx, max_iter=10, seed=42, max_points=200_000).generate()
    assert_meshes_equal(mesh, again)


def test_constraints_preserved_tagged_and_deterministic() -> None:
    outer = _rect(0.0, 0.0, 12_000.0, 10_000.0)
    breakwater = np.array([[2000.0, 5000.0], [8000.0, 5000.0]])
    channel = np.array([[9000.0, 1500.0], [9000.0, 8500.0]])
    geodata = GeoData.from_planar(
        [(outer, [])],
        constraints=[
            {"geometry": breakwater, "tag": "breakwater"},
            ConstraintLine(channel, "channel"),
        ],
    )
    assert [c.tag for c in geodata.constraints] == ["breakwater", "channel"]
    assert len(geodata.constraints_flat) == 2

    edgefx = EdgeFx(geodata, h0=800.0, max_el=2000.0, grade=0.2, grid_spacing=400.0)
    mesh = MeshGen(geodata, edgefx, max_iter=10, seed=5, max_points=200_000).generate()
    assert_mesh_invariants(mesh, min_angle_deg=6.0, median_angle_deg=25.0)
    assert [g.tag for g in mesh.constraint_groups] == ["breakwater", "channel"]
    assert np.all(signed_areas(mesh) > 0.0)

    elem_edges: set[tuple[int, int]] = set()
    for tri in mesh.elements.astype(int):
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            elem_edges.add((min(a, b), max(a, b)))
    for group in mesh.constraint_groups:
        nodes = [int(v) for v in group.nodes]
        for a, b in zip(nodes, nodes[1:], strict=False):
            assert (min(a, b), max(a, b)) in elem_edges
        if group.closed:
            assert (min(nodes[-1], nodes[0]), max(nodes[-1], nodes[0])) in elem_edges
    first_nodes = mesh.constraint_groups[0].nodes
    assert np.allclose(mesh.nodes[first_nodes, 1], 5000.0, atol=1e-6)
    second_nodes = mesh.constraint_groups[1].nodes
    assert np.allclose(mesh.nodes[second_nodes, 0], 9000.0, atol=1e-6)
    assert mesh.constraint_edges.shape[1] == 2
    for edge in mesh.constraint_edges:
        assert tuple(int(v) for v in edge) in elem_edges

    again = MeshGen(geodata, edgefx, max_iter=10, seed=5, max_points=200_000).generate()
    assert_meshes_equal(mesh, again)

    mesh.cleanup(smoothing_iterations=3)
    assert mesh.validate().valid
    assert [g.tag for g in mesh.constraint_groups] == ["breakwater", "channel"]
    for edge in mesh.constraint_edges:
        assert tuple(int(v) for v in edge) in elem_edges


def test_constraints_shapely_geojson_and_closed_loop() -> None:
    shapely = pytest.importorskip("shapely")
    from shapely.geometry import LineString

    outer = _rect(0.0, 0.0, 12_000.0, 10_000.0)
    geojson = {"type": "LineString", "coordinates": [[1000.0, 1000.0], [2500.0, 1500.0]]}
    geodata = GeoData.from_planar(
        [(outer, [])],
        constraints=[
            LineString([(2000.0, 8000.0), (6000.0, 8000.0)]),
            geojson,
            {"geometry": LineString([(8000.0, 2000.0), (10_000.0, 2000.0)]), "tag": "seawall"},
        ],
    )
    tags = [tag for _, tag in geodata.constraints_m]
    assert tags == ["constraint", "constraint", "seawall"]

    ring = np.array(
        [[4000, 4000], [6000, 4000], [6000, 6000], [4000, 6000], [4000, 4000]], dtype=float
    )
    closed_gd = GeoData.from_planar(
        [(outer, [])], constraints=[{"geometry": ring, "tag": "revetment"}]
    )
    mesh = MeshGen(closed_gd, h=1200.0, max_iter=8, seed=3, max_points=100_000).generate()
    assert mesh.validate().valid
    assert len(mesh.constraint_groups) == 1
    group = mesh.constraint_groups[0]
    assert group.tag == "revetment" and group.closed
    elem_edges = {
        (min(int(a), int(b)), max(int(a), int(b)))
        for tri in mesh.elements.astype(int)
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0]))
    }
    for edge in mesh.constraint_edges:
        assert tuple(int(v) for v in edge) in elem_edges

    # GeoData.from_files transforms lon/lat constraints into metric coordinates.
    gdf = GeoData.from_files(
        (105.0, -6.5, 105.6, -5.9),
        constraints=[{"geometry": [[105.2, -6.2], [105.4, -6.2]], "tag": "breakwater"}],
    )
    assert gdf.constraints_m[0][1] == "breakwater"
    expected = gdf.to_metric(np.array([[105.2, -6.2], [105.4, -6.2]]))
    assert np.allclose(gdf.constraints_m[0][0], expected)

    # Invalid constraint inputs fail clearly.
    with pytest.raises(ValueError, match="unsupported constraint geometry"):
        GeoData.from_planar(
            [(outer, [])],
            constraints=[shapely.geometry.Polygon([(0, 0), (10, 0), (10, 10)])],
        )
    with pytest.raises(ValueError, match="strictly inside"):
        bad = GeoData.from_planar(
            [(outer, [])], constraints=[np.array([[-100.0, 100.0], [1000.0, 100.0]])]
        )
        MeshGen(bad, h=1000.0, max_iter=6, seed=1).generate()
    with pytest.raises(ValueError, match="intersects|self-intersects"):
        crossing = GeoData.from_planar(
            [(outer, [])],
            constraints=[
                np.array([[2000.0, 2000.0], [8000.0, 8000.0]]),
                np.array([[2000.0, 8000.0], [8000.0, 2000.0]]),
            ],
        )
        MeshGen(crossing, h=1000.0, max_iter=6, seed=1).generate()


def _geodesic_region_means(mesh, geodata: GeoData, h0: float) -> tuple[float, float, float]:
    pyproj = pytest.importorskip("pyproj")
    geod = pyproj.Geod(ellps="WGS84")
    ll = mesh.to_lonlat()
    elems = mesh.elements.astype(np.int64)
    edges = np.vstack([elems[:, [0, 1]], elems[:, [1, 2]], elems[:, [2, 0]]])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    a, b = edges[:, 0], edges[:, 1]
    _, _, dist = geod.inv(ll.x[a], ll.y[a], ll.x[b], ll.y[b])
    mx = 0.5 * (mesh.x[a] + mesh.x[b])
    my = 0.5 * (mesh.y[a] + mesh.y[b])
    boundary = {tuple(sorted((int(u), int(v)))) for u, v in mesh.boundary_edges}
    interior = np.array([tuple(int(v) for v in e) not in boundary for e in edges])
    bb = geodata.bounds
    db = np.minimum.reduce([mx - bb[0], bb[2] - mx, my - bb[1], bb[3] - my])
    cx, cy = 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])
    corners = [(bb[0], bb[1]), (bb[0], bb[3]), (bb[2], bb[1]), (bb[2], bb[3])]
    near_corner = np.minimum.reduce([np.hypot(mx - ac, my - bc) for ac, bc in corners])
    center_sel = interior & (db > 2.0 * h0) & (np.hypot(mx - cx, my - cy) < 6.0 * h0)
    corner_sel = interior & (db > 2.0 * h0) & (near_corner < 8.0 * h0)
    assert center_sel.sum() > 50 and corner_sel.sum() > 50
    center_mean = float(dist[center_sel].mean())
    corner_mean = float(dist[corner_sel].mean())
    return center_mean, corner_mean, center_mean / corner_mean


def test_projection_scale_factor_and_wide_domain_geodesic_accuracy() -> None:
    pyproj = pytest.importorskip("pyproj")
    planar = GeoData.from_planar([(_rect(0.0, 0.0, 2000.0, 1000.0), [])])
    assert planar.projection_scale_factor(np.array([500.0, 500.0])) == pytest.approx(1.0)
    planar_ef = EdgeFx(planar, h0=200.0, grade=0.2)
    assert np.allclose(planar_ef.scale_factor_values, 1.0)

    # Wide multi-degree domain (Java Sea / Indonesia scale).
    geodata = GeoData.from_files((95.0, -12.0, 120.0, 2.0))
    bb = geodata.bounds
    center = np.array([0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])])
    corners = [
        np.array([bb[0], bb[1]]),
        np.array([bb[0], bb[3]]),
        np.array([bb[2], bb[1]]),
        np.array([bb[2], bb[3]]),
    ]
    k_center = geodata.projection_scale_factor(center)
    k_corner = max(geodata.projection_scale_factor(c) for c in corners)
    assert k_center == pytest.approx(1.0, abs=5e-4)
    assert k_corner > 1.01
    # Compare with the spherical stereographic scale 2 / (1 + cos(theta)).
    geod = pyproj.Geod(ellps="WGS84")
    center_ll = geodata.to_lonlat(center)
    corner_ll = geodata.to_lonlat(corners[1])
    _, _, great_circle = geod.inv(center_ll[0], center_ll[1], corner_ll[0], corner_ll[1])
    theta = great_circle / 6_371_008.8
    spherical_scale = 2.0 / (1.0 + np.cos(theta))
    assert k_corner == pytest.approx(spherical_scale, abs=3e-3)

    h0 = 40_000.0
    edgefx = EdgeFx(geodata, h0=h0, max_el=h0, grade=0.2, grid_spacing=h0)
    assert edgefx.scale_factor(center) == pytest.approx(1.0, abs=1e-3)
    assert edgefx.scale_factor(corners[1]) == pytest.approx(k_corner, abs=5e-3)
    assert edgefx.scale_factor_values.max() > 1.01
    assert edgefx.scale_factor_values.min() >= 1.0

    mesh = MeshGen(geodata, edgefx, max_iter=10, seed=3, max_points=200_000).generate()
    assert mesh.validate().valid
    center_mean, corner_mean, ratio = _geodesic_region_means(mesh, geodata, h0)
    assert center_mean / h0 == pytest.approx(1.0, abs=0.05)
    assert corner_mean / h0 == pytest.approx(1.0, abs=0.05)
    assert ratio == pytest.approx(1.0, abs=0.02)

    # Constant-h MeshGen path also applies the scale-factor grid.
    mesh_h = MeshGen(geodata, h=h0, max_iter=10, seed=3, max_points=200_000).generate()
    assert mesh_h.validate().valid
    center_h, corner_h, ratio_h = _geodesic_region_means(mesh_h, geodata, h0)
    assert center_h / h0 == pytest.approx(1.0, abs=0.05)
    assert corner_h / h0 == pytest.approx(1.0, abs=0.05)
    assert ratio_h == pytest.approx(1.0, abs=0.02)


def test_refinement_and_constraints_combined_planar_mesh() -> None:
    outer = _rect(0.0, 0.0, 12_000.0, 10_000.0)
    port = np.array(
        [[3000, 3000], [3000, 7000], [7000, 7000], [7000, 3000], [3000, 3000]], dtype=float
    )
    breakwater = np.array([[2500.0, 7500.0], [7500.0, 7500.0]], dtype=float)
    geodata = GeoData.from_planar(
        [(outer, [])], constraints=[{"geometry": breakwater, "tag": "breakwater"}]
    )
    edgefx = EdgeFx(
        geodata,
        h0=800.0,
        max_el=2000.0,
        grade=0.2,
        grid_spacing=200.0,
        refinements=[RefinementZone(port, 250.0, 500.0, kind="polygon", tag="port")],
    )
    mesh = MeshGen(geodata, edgefx, max_iter=10, seed=11, max_points=200_000).generate()
    assert_mesh_invariants(mesh, min_angle_deg=8.0, median_angle_deg=28.0)
    assert mesh.constraint_groups[0].tag == "breakwater"
    group_nodes = mesh.constraint_groups[0].nodes
    assert np.allclose(mesh.nodes[group_nodes, 1], 7500.0, atol=1e-6)
    assert mesh.quality()["min_angle_deg"] >= 15.0
