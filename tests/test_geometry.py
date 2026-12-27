from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from oceanmesh_rs import GeoData, dpoly, inpoly, limgrad


def test_inpoly_and_dpoly_handle_holes_and_boundary() -> None:
    outer = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    hole = np.array([[3.0, 3.0], [7.0, 3.0], [7.0, 7.0], [3.0, 7.0]])
    domain = GeoData.from_planar([(outer, [hole])])
    points = np.array(
        [
            [1.0, 1.0],  # water
            [5.0, 5.0],  # hole
            [3.0, 5.0],  # hole boundary (inclusive)
            [0.0, 5.0],  # exterior boundary (inclusive)
            [-1.0, 5.0],  # outside
            [11.0, 11.0],  # outside
        ]
    )
    inside = inpoly(points, domain)
    assert inside.tolist() == [True, False, True, True, False, False]
    assert inpoly(points, domain, parallel=False).tolist() == inside.tolist()

    dist = dpoly(points, domain)
    assert np.allclose(dist[[0, 4, 5]], [-1.0, 1.0, np.hypot(1.0, 1.0)])
    assert dist[1] > 0.0  # inside the land hole -> outside water
    assert dist[2] == 0.0  # hole boundary
    assert dist[3] == 0.0  # exterior boundary
    assert np.allclose(dpoly(points, domain, parallel=False), dist)
    for p, flag, d in zip(points, inside, dist, strict=True):
        if abs(d) > 1e-12:
            assert (d < 0.0) == bool(flag), p


@settings(max_examples=12, deadline=None)
@given(
    nx=st.integers(min_value=4, max_value=14),
    ny=st.integers(min_value=4, max_value=14),
    seed=st.integers(min_value=0, max_value=2**32 - 1),
    grade=st.floats(min_value=0.02, max_value=0.5),
)
def test_limgrad_satisfies_gradient_inequality(nx: int, ny: int, seed: int, grade: float) -> None:
    rng = np.random.default_rng(seed)
    dx = rng.uniform(50.0, 300.0, size=nx - 1)
    dy = rng.uniform(50.0, 300.0, size=ny - 1)
    x = np.concatenate([[0.0], np.cumsum(dx)])
    y = np.concatenate([[0.0], np.cumsum(dy)])
    h = rng.uniform(20.0, 4000.0, size=(ny, nx))
    limited = limgrad(x, y, h, grade)
    assert limited.shape == h.shape
    assert np.all(limited <= h + 1e-9)
    assert np.all(limited > 0.0)
    horizontal = np.abs(np.diff(limited, axis=1))
    vertical = np.abs(np.diff(limited, axis=0))
    assert np.all(horizontal <= grade * dx[None, :] + 1e-7 * np.maximum(limited[:, 1:], 1.0))
    assert np.all(vertical <= grade * dy[:, None] + 1e-7 * np.maximum(limited[1:, :], 1.0))


def test_limgrad_rejects_bad_shapes() -> None:
    x = np.arange(4.0)
    y = np.arange(3.0)
    with np.testing.assert_raises(ValueError):
        limgrad(x, y, np.ones((4, 3)), 0.2)
    with np.testing.assert_raises(ValueError):
        limgrad(x, y, np.full((3, 4), np.nan), 0.2)
