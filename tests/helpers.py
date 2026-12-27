from __future__ import annotations

import numpy as np
from oceanmesh_rs import Mesh


def signed_areas(mesh: Mesh) -> np.ndarray:
    tri = mesh.nodes[mesh.elements.astype(np.int64)]
    a = tri[:, 0]
    b = tri[:, 1]
    c = tri[:, 2]
    return 0.5 * (
        (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    )


def assert_mesh_invariants(
    mesh: Mesh,
    *,
    min_angle_deg: float = 5.0,
    median_angle_deg: float = 25.0,
) -> None:
    """Enforce strictly positive areas, 2-manifold edges, and valid topology."""
    assert mesh.n_nodes > 0
    assert mesh.n_elements > 0
    assert mesh.nodes.shape == (mesh.n_nodes, 2)
    assert mesh.elements.shape == (mesh.n_elements, 3)
    assert np.isfinite(mesh.nodes).all()
    assert np.isfinite(mesh.z).all()
    elems = mesh.elements.astype(np.int64)
    assert elems.min() >= 0
    assert elems.max() < mesh.n_nodes

    areas = signed_areas(mesh)
    assert np.all(areas > 0.0), f"non-positive area found: min={areas.min()}"
    assert np.all(np.isfinite(areas))

    all_edges = np.vstack([elems[:, [0, 1]], elems[:, [1, 2]], elems[:, [2, 0]]])
    all_edges.sort(axis=1)
    unique_edges, counts = np.unique(all_edges, axis=0, return_counts=True)
    assert counts.min() >= 1
    assert counts.max() <= 2, f"non-manifold edge shared by {counts.max()} triangles"
    assert np.any(counts == 1), "mesh has no boundary edges"

    report = mesh.validate()
    assert report.valid, f"topology errors: {report.errors}"
    assert report.n_boundary_loops >= 1
    assert report.n_components >= 1

    quality = mesh.quality()
    assert np.isfinite(quality["min_angle_deg"])
    assert quality["min_angle_deg"] > min_angle_deg, quality
    assert quality["median_min_angle_deg"] > median_angle_deg, quality
    assert quality["min_area"] > 0.0
    assert quality["mean_quality"] > 0.6, quality
    assert 0.0 <= quality["max_skewness"] <= 1.0, quality
    assert 0.0 <= quality["mean_skewness"] <= quality["max_skewness"] + 1e-12, quality
    assert 0.0 <= quality["rx0"] <= 1.0, quality
    assert quality["rx0"] == quality["rx0_max"]
    assert np.isfinite(quality["cfl_dt"]) and quality["cfl_dt"] > 0.0, quality


def assert_meshes_equal(a: Mesh, b: Mesh) -> None:
    assert a.title == b.title
    assert np.array_equal(a.nodes, b.nodes)
    assert np.array_equal(a.z, b.z)
    assert np.array_equal(a.elements, b.elements)
    assert len(a.nodestrings) == len(b.nodestrings)
    for left, right in zip(a.nodestrings, b.nodestrings, strict=True):
        assert left.tag == right.tag
        assert np.array_equal(left.nodes, right.nodes)
    assert len(a.constraint_groups) == len(b.constraint_groups)
    for left, right in zip(a.constraint_groups, b.constraint_groups, strict=True):
        assert left.tag == right.tag
        assert left.closed == right.closed
        assert np.array_equal(left.nodes, right.nodes)
