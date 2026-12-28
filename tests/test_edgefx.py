from __future__ import annotations

import numpy as np
import pytest
from oceanmesh_rs import EdgeFx, GeoData, dpoly


def _rect(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)


def _max_grid_gradient(edgefx: EdgeFx) -> float:
    vals = edgefx.values
    x = edgefx.x
    y = edgefx.y
    dx = np.diff(x)[None, :]
    dy = np.diff(y)[:, None]
    gx = np.abs(np.diff(vals, axis=1)) / dx
    gy = np.abs(np.diff(vals, axis=0)) / dy
    return float(max(gx.max(), gy.max()))


def test_constant_edgefx() -> None:
    geodata = GeoData.from_planar([_rect(0.0, 0.0, 4000.0, 3000.0)])
    ef = EdgeFx(geodata, h0=500.0, max_el=1200.0, grade=0.22)
    assert ef.component_names == []
    assert np.allclose(ef.values, 500.0)
    assert ef.sample(np.array([1000.0, 1500.0])) == pytest.approx(500.0)
    assert ef.stats()["min"] == pytest.approx(500.0)
    assert _max_grid_gradient(ef) <= 0.22 + 1e-9
    assert "constant" in repr(ef)


def test_shoreline_distance_formula(annulus_geodata: GeoData) -> None:
    # Large grade disables smoothing so the raw distance formula can be checked.
    ef = EdgeFx(annulus_geodata, h0=500.0, max_el=3000.0, dis=0.10, grade=100.0)
    comp = ef.component("dis")
    pts = np.array([[50.0, 6000.0], [1000.0, 6000.0], [2000.0, 6000.0]])
    expected = 500.0 + 0.10 * np.abs(dpoly(pts, annulus_geodata))
    assert comp[0, 0] == pytest.approx(500.0)
    assert ef.sample(pts[:1])[0] == pytest.approx(expected[0], rel=1e-3)
    # Final values are clipped into [h0, max_el].
    assert ef.values.min() >= 500.0 - 1e-9
    assert ef.values.max() <= 3000.0 + 1e-9
    # A large grade leaves the linear shoreline ramp essentially intact.
    assert ef.sample(pts[2:3])[0] > ef.sample(pts[0:1])[0]


def test_wavelength_and_slope_components() -> None:
    xs = np.linspace(0.0, 10_000.0, 21)
    ys = np.linspace(0.0, 10_000.0, 21)
    xx, yy = np.meshgrid(xs, ys)
    # Depth increases eastward: z = -(100 + 0.02*x) - 0.005*y.
    # Elevation arrays are north-up (row 0 = north), matching GeoTIFF convention.
    elevation = np.flipud(-(100.0 + 0.02 * xx) - 0.005 * yy)
    geodata = GeoData.from_planar(
        [_rect(0.0, 0.0, 10_000.0, 10_000.0)],
        elevation=elevation,
        elevation_bounds=(0.0, 0.0, 10_000.0, 10_000.0),
    )
    ef_wl = EdgeFx(geodata, h0=200.0, max_el=5000.0, wl=50.0, grade=100.0)
    period = 12.42 * 3600.0
    depth_center = 100.0 + 0.02 * 5000.0 + 0.005 * 5000.0
    expected_center = period * np.sqrt(9.807 * depth_center) / 50.0
    idx = np.argmin(np.abs(ef_wl.x - 5000.0))
    idy = np.argmin(np.abs(ef_wl.y - 5000.0))
    assert ef_wl.component("wl")[idy, idx] == pytest.approx(expected_center, rel=0.02)

    ef_slp = EdgeFx(geodata, h0=200.0, max_el=5000.0, slp=40.0, slope_smooth=0, grade=100.0)
    comp = ef_slp.component("slp")
    assert np.isfinite(comp).all()
    slope = np.hypot(0.02, 0.005)
    expected_slope_center = (2.0 * np.pi / 40.0) * depth_center / (slope + np.finfo(float).eps)
    assert comp[idy, idx] == pytest.approx(expected_slope_center, rel=0.02)
    assert _max_grid_gradient(ef_wl) <= 100.0 + 1e-6


def test_final_gradient_limit_and_cfl() -> None:
    geodata = GeoData.from_planar(
        [_rect(0.0, 0.0, 12_000.0, 12_000.0)],
        elevation=-np.linspace(5.0, 80.0, 25)[None, :].repeat(25, axis=0),
        elevation_bounds=(0.0, 0.0, 12_000.0, 12_000.0),
    )
    ef = EdgeFx(geodata, h0=120.0, max_el=4000.0, dis=0.15, wl=60.0, grade=0.2)
    assert set(ef.component_names) == {"dis", "wl"}
    assert _max_grid_gradient(ef) <= 0.2 + 1e-7
    assert ef.values.min() >= 120.0 - 1e-9
    assert ef.values.max() <= 4000.0 + 1e-9
    assert ef.stats()["min"] < ef.stats()["max"]

    ef_cfl = EdgeFx(geodata, h0=120.0, max_el=4000.0, dis=0.15, wl=60.0, grade=0.2, dt=2.0)
    assert ef_cfl.stats()["min"] >= 120.0 - 1e-9
    assert np.isfinite(ef_cfl.values).all()


def test_steep_cfl_floor_and_gradient_hold_together() -> None:
    depth = np.tile(np.linspace(2.0, 1500.0, 21), (21, 1))
    geodata = GeoData.from_planar(
        [_rect(0.0, 0.0, 2000.0, 2000.0)],
        elevation=-np.flipud(depth),
        elevation_bounds=(0.0, 0.0, 2000.0, 2000.0),
    )
    ef = EdgeFx(geodata, h0=100.0, max_el=1000.0, grade=0.1, dt=6.0, max_cr=0.5)
    assert _max_grid_gradient(ef) <= 0.1 + 1e-9
    local_depth = np.maximum(-ef.elevation, 1.0)
    speed = np.sqrt(9.807 * local_depth) + np.sqrt(9.807 / local_depth)
    assert np.max(6.0 * speed / ef.values) <= 0.5 + 1e-9


def test_feature_size_and_channel_sizing(strait_geodata: GeoData) -> None:
    ef_fs = EdgeFx(strait_geodata, h0=300.0, max_el=1500.0, fs=8.0, grade=0.2)
    assert "fs" in ef_fs.component_names
    assert np.isfinite(ef_fs.values).all()
    assert _max_grid_gradient(ef_fs) <= 0.2 + 1e-7

    channel = np.array([[6500.0, 0.0], [6500.0, 6000.0], [9500.0, 6000.0]])
    ef_ch = EdgeFx(
        strait_geodata,
        h0=200.0,
        max_el=2000.0,
        ch=8.0,
        min_el_ch=250.0,
        channels=[channel],
        channel_buffer=1200.0,
        grade=0.3,
    )
    comp = ef_ch.component("ch")
    finite = comp[np.isfinite(comp)]
    assert finite.size > 0
    assert finite.min() >= 250.0 - 1e-9
    assert ef_ch.values.min() >= 200.0 - 1e-9


def test_blend_and_nested_size_functions(annulus_geodata: GeoData) -> None:
    a = EdgeFx(annulus_geodata, h0=600.0, max_el=2000.0, dis=0.05, grade=50.0)
    b = EdgeFx(annulus_geodata, h0=600.0, max_el=2000.0, dis=0.15, grade=50.0)
    blended = a.blend(b, 0.5)
    mask = GeoData.from_planar([_rect(0.0, 0.0, 4000.0, 12_000.0)])
    nested = a.nest_inside(b, mask=mask)
    assert np.allclose(blended.values, 0.5 * (a.values + b.values), atol=1e-6)
    # Nested replacement affects the western part and leaves the eastern part.
    assert nested.sample(np.array([1000.0, 1000.0])) == pytest.approx(
        b.sample(np.array([1000.0, 1000.0])), rel=1e-6
    )
    assert nested.sample(np.array([11000.0, 1000.0])) == pytest.approx(
        a.sample(np.array([11000.0, 1000.0])), rel=1e-6
    )


def test_bathymetry_dependent_options_require_elevation() -> None:
    geodata = GeoData.from_planar([_rect(0.0, 0.0, 1000.0, 1000.0)])
    with pytest.raises(ValueError, match="bathymetry"):
        EdgeFx(geodata, h0=100.0, wl=50.0)
    with pytest.raises(ValueError, match="channels"):
        geodata_b = GeoData.from_planar(
            [_rect(0.0, 0.0, 1000.0, 1000.0)],
            elevation=np.full((5, 5), -10.0),
            elevation_bounds=(0.0, 0.0, 1000.0, 1000.0),
        )
        EdgeFx(geodata_b, h0=100.0, ch=10.0)
