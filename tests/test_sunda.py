from __future__ import annotations

from pathlib import Path

import numpy as np
from oceanmesh_rs import EdgeFx, GeoData, Mesh, MeshGen, dpoly

from .helpers import assert_mesh_invariants, assert_meshes_equal


def _mesh_sunda(geodata: GeoData, *, seed: int = 1) -> Mesh:
    edgefx = EdgeFx(
        geodata,
        h0=1500.0,
        max_el=4000.0,
        dis=0.12,
        wl=60.0,
        grade=0.2,
    )
    return MeshGen(
        geodata,
        edgefx,
        max_iter=10,
        seed=seed,
        max_points=80_000,
        title="Sunda Strait / Banten regression mesh",
    ).generate()


def test_sunda_banten_fixture_has_real_islands_and_bathymetry(sunda_geodata: GeoData) -> None:
    assert sunda_geodata.has_elevation
    assert sunda_geodata.bbox_lonlat == (105.05, -6.95, 106.65, -5.70)
    exterior, holes = sunda_geodata.polygons_m[0]
    assert len(exterior) > 50
    assert len(holes) >= 20, "Sunda/Banten fixture should include many islands"
    assert len(sunda_geodata.open_boundaries_m) >= 3

    # Sangiang and Panaitan islands are land holes in the water domain.
    sangiang = sunda_geodata.to_metric(np.array([105.49, -5.95]))
    panaitan = sunda_geodata.to_metric(np.array([105.22, -6.60]))
    dist = dpoly(np.vstack([sangiang, panaitan]), sunda_geodata)
    assert np.all(dist > 0.0), f"island centroids should be outside water: {dist}"


def test_sunda_strait_mesh_invariants(sunda_geodata: GeoData, tmp_path: Path) -> None:
    mesh = _mesh_sunda(sunda_geodata)
    assert_mesh_invariants(mesh, min_angle_deg=20.0, median_angle_deg=30.0)
    assert mesh.quality()["min_angle_deg"] >= 20.0, "Sunda/Banten min-angle regression"
    assert mesh.title.startswith("Sunda Strait")
    report = mesh.validate()
    assert report.n_components == 1
    assert report.n_boundary_loops >= 10

    # Multi-island boundary tagging: open ocean segments plus land/island loops.
    assert len(mesh.open_nodestrings) >= 2
    assert len(mesh.land_nodestrings) >= 5
    assert {ns.tag for ns in mesh.nodestrings} == {"open", "land"}

    # Steep shallow-to-deep transition: shallow Java Sea / coastal shelf present
    # alongside deep Indian Ocean troughs south/west of the strait.
    assert mesh.z.min() < -1000.0, f"missing deep water: {mesh.z.min()}"
    assert mesh.z.max() > -80.0, f"missing shallow shelf: {mesh.z.max()}"
    assert np.isfinite(mesh.z).all()

    # Determinism and lossless native I/O round-trips.
    again = _mesh_sunda(sunda_geodata)
    assert_meshes_equal(mesh, again)

    for name, fmt, write in [
        ("sunda.14", "fort14", mesh.write_fort14),
        ("sunda.gr3", "gr3", mesh.write_gr3),
        ("sunda.2dm", "2dm", mesh.write_2dm),
    ]:
        path = tmp_path / name
        write(path)
        back = Mesh.read(path)
        assert np.array_equal(mesh.nodes, back.nodes), name
        assert np.array_equal(mesh.z, back.z), name
        assert np.array_equal(mesh.elements, back.elements), name
        assert len(back.nodestrings) == len(mesh.nodestrings), name
        for left, right in zip(mesh.nodestrings, back.nodestrings, strict=True):
            assert left.tag == right.tag, fmt
            assert np.array_equal(left.nodes, right.nodes), fmt
        assert_mesh_invariants(back, min_angle_deg=20.0, median_angle_deg=30.0)


def test_banten_coastal_domain_meshes() -> None:
    fixture = Path(__file__).parent / "fixtures"
    bbox = (105.55, -6.75, 106.65, -5.75)
    geodata = GeoData.from_files(
        bbox,
        fixture / "sunda_banten_land.geojson",
        fixture / "sunda_banten_bathy.tif",
    )
    edgefx = EdgeFx(geodata, h0=1600.0, max_el=4200.0, dis=0.12, wl=60.0, grade=0.2)
    mesh = MeshGen(
        geodata, edgefx, max_iter=10, seed=5, max_points=80_000, title="Banten coastal mesh"
    ).generate()
    assert_mesh_invariants(mesh, min_angle_deg=20.0, median_angle_deg=30.0)
    assert len(mesh.open_nodestrings) >= 2
    assert len(mesh.land_nodestrings) >= 2
    assert mesh.z.min() < -100.0
    assert mesh.z.max() > -80.0
