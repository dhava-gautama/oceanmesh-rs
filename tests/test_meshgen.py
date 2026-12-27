from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from oceanmesh_rs import EdgeFx, GeoData, Mesh, MeshGen

from .helpers import assert_mesh_invariants, assert_meshes_equal, signed_areas


def _rect(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)


def _annulus_mesh(annulus_geodata: GeoData) -> Mesh:
    edgefx = EdgeFx(annulus_geodata, h0=600.0, max_el=2500.0, dis=0.08, wl=60.0, grade=0.2)
    return MeshGen(
        annulus_geodata, edgefx, max_iter=12, seed=7, title="annulus regression"
    ).generate()


def test_annulus_mesh_invariants_and_boundary_tags(annulus_geodata: GeoData) -> None:
    mesh = _annulus_mesh(annulus_geodata)
    assert_mesh_invariants(mesh, min_angle_deg=8.0, median_angle_deg=30.0)
    assert mesh.title == "annulus regression"
    report = mesh.validate()
    assert report.n_boundary_loops == 2
    assert report.n_components == 1
    assert len(mesh.open_nodestrings) == 1
    assert len(mesh.land_nodestrings) >= 2

    open_ns = mesh.open_nodestrings[0]
    assert len(open_ns) >= 2
    assert np.allclose(mesh.nodes[open_ns.nodes, 1], 0.0, atol=1e-6)
    tags = {ns.tag for ns in mesh.nodestrings}
    assert tags == {"open", "land"}

    # Bathymetry sampled from the 25x25 source grid: z = -20 - 0.02 y - 0.005 x.
    assert mesh.z.min() >= -320.0 - 1e-6
    assert mesh.z.max() <= -20.0 + 1e-6
    expected_area = 12_000.0**2 - 4_000.0**2
    assert mesh.total_area() == pytest.approx(expected_area, rel=2e-3)

    cfl = mesh.quality(dt=2.0)
    assert cfl["cfl_min"] is not None and cfl["cfl_max"] is not None
    assert 0.0 < cfl["cfl_min"] <= cfl["cfl_max"]


def test_byte_determinism_and_lossless_roundtrip(annulus_geodata: GeoData, tmp_path: Path) -> None:
    mesh_a = _annulus_mesh(annulus_geodata)
    mesh_b = _annulus_mesh(annulus_geodata)
    assert_meshes_equal(mesh_a, mesh_b)

    writers = {
        "fort.14": ("fort14", mesh_a.write_fort14),
        "mesh.gr3": ("gr3", mesh_a.write_gr3),
        "mesh.2dm": ("2dm", mesh_a.write_2dm),
        "mesh.msh": ("msh", mesh_a.write_msh),
    }
    mesh_b_files = {
        "fort.14": mesh_b.write_fort14,
        "mesh.gr3": mesh_b.write_gr3,
        "mesh.2dm": mesh_b.write_2dm,
        "mesh.msh": mesh_b.write_msh,
    }
    for name, (fmt, writer) in writers.items():
        path_a = tmp_path / "a" / name
        path_b = tmp_path / "b" / name
        writer(path_a)
        mesh_b_files[name](path_b)
        assert path_a.read_bytes() == path_b.read_bytes(), f"{fmt} output differs"
        assert path_a.stat().st_size > 100

        back = Mesh.read(path_a)
        assert np.array_equal(mesh_a.nodes, back.nodes)
        assert np.array_equal(mesh_a.z, back.z)
        assert np.array_equal(mesh_a.elements, back.elements)
        if fmt in {"fort14", "gr3", "2dm"}:
            assert len(back.nodestrings) == len(mesh_a.nodestrings)
            for left, right in zip(mesh_a.nodestrings, back.nodestrings, strict=True):
                assert left.tag == right.tag
                assert np.array_equal(left.nodes, right.nodes)
        assert_mesh_invariants(back, min_angle_deg=8.0, median_angle_deg=30.0)

    swan_path = tmp_path / "open.swan"
    mesh_a.write_swan_boundary(swan_path)
    swan_lines = swan_path.read_text().strip().splitlines()
    assert swan_lines[0].startswith("! SWAN")
    assert len(swan_lines) == 2 + len(mesh_a.open_nodestrings)
    assert all(len(line.split()) == 5 for line in swan_lines[2:])


def test_synthetic_strait_resolves_narrow_passage(strait_geodata: GeoData) -> None:
    edgefx = EdgeFx(strait_geodata, h0=300.0, max_el=1400.0, dis=0.06, wl=60.0, grade=0.2)
    mesh = MeshGen(strait_geodata, edgefx, max_iter=14, seed=11).generate()
    assert_mesh_invariants(mesh, min_angle_deg=8.0, median_angle_deg=30.0)

    centroids = mesh.nodes[mesh.elements.astype(np.int64)].mean(axis=1)
    in_passage = (
        (centroids[:, 0] > 6_650.0)
        & (centroids[:, 0] < 9_350.0)
        & (centroids[:, 1] > 2_000.0)
        & (centroids[:, 1] < 4_000.0)
    )
    assert in_passage.sum() > 20, "narrow passage was not resolved"
    # No element centroid falls inside either island hole.
    west_island = (
        (centroids[:, 0] > 500.0)
        & (centroids[:, 0] < 6_400.0)
        & (centroids[:, 1] > 1_900.0)
        & (centroids[:, 1] < 4_100.0)
    )
    east_island = (
        (centroids[:, 0] > 9_600.0)
        & (centroids[:, 0] < 15_500.0)
        & (centroids[:, 1] > 1_900.0)
        & (centroids[:, 1] < 4_100.0)
    )
    assert not np.any(west_island)
    assert not np.any(east_island)

    assert len(mesh.open_nodestrings) >= 2
    assert len(mesh.land_nodestrings) >= 2
    expected_area = 16_000.0 * 6_000.0 - 2.0 * 6_100.0 * 2_400.0
    assert mesh.total_area() == pytest.approx(expected_area, rel=3e-3)
    assert np.all(signed_areas(mesh) > 0.0)


@settings(
    max_examples=5,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(
    seed=st.integers(min_value=0, max_value=100_000),
    fill=st.floats(min_value=0.9, max_value=1.15),
    h_fraction=st.floats(min_value=0.08, max_value=0.14),
)
def test_hypothesis_mesh_invariants(seed: int, fill: float, h_fraction: float) -> None:
    size = 6_000.0
    outer = _rect(0.0, 0.0, size, size)
    hole = _rect(0.25 * size, 0.25 * size, 0.75 * size, 0.75 * size)
    geodata = GeoData.from_planar([(outer, [hole])])
    h0 = size * h_fraction
    edgefx = EdgeFx(geodata, h0=h0, max_el=2.0 * h0, dis=0.06, grade=0.2)
    mesh = MeshGen(
        geodata,
        edgefx,
        max_iter=8,
        seed=seed,
        fill_factor=fill,
        max_points=30_000,
    ).generate()
    assert_mesh_invariants(mesh, min_angle_deg=6.0, median_angle_deg=22.0)
    expected_area = size * size - (0.5 * size) ** 2
    assert mesh.total_area() == pytest.approx(expected_area, rel=5e-3)

    repeat = MeshGen(
        geodata,
        edgefx,
        max_iter=8,
        seed=seed,
        fill_factor=fill,
        max_points=30_000,
    ).generate()
    assert_meshes_equal(mesh, repeat)
