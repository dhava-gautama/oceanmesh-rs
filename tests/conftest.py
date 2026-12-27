from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from oceanmesh_rs import GeoData

FIXTURE_DIR = Path(__file__).parent / "fixtures"
SUNDA_BBOX = (105.05, -6.95, 106.65, -5.70)


def _rect(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)


@pytest.fixture(scope="session")
def annulus_geodata() -> GeoData:
    outer = _rect(0.0, 0.0, 12_000.0, 12_000.0)
    hole = _rect(4_000.0, 4_000.0, 8_000.0, 8_000.0)
    ys = np.linspace(0.0, 12_000.0, 25)
    xs = np.linspace(0.0, 12_000.0, 25)
    xx, yy = np.meshgrid(xs, ys)
    elevation = np.flipud(-20.0 - 0.02 * yy - 0.005 * xx)
    open_boundaries = [
        np.array([[0.0, 0.0], [12_000.0, 0.0]]),
    ]
    return GeoData.from_planar(
        [(outer, [hole])],
        open_boundaries=open_boundaries,
        elevation=elevation,
        elevation_bounds=(0.0, 0.0, 12_000.0, 12_000.0),
    )


@pytest.fixture(scope="session")
def strait_geodata() -> GeoData:
    """Synthetic east-west strait with two islands and a narrow central passage."""
    outer = _rect(0.0, 0.0, 16_000.0, 6_000.0)
    west_island = _rect(400.0, 1_800.0, 6_500.0, 4_200.0)
    east_island = _rect(9_500.0, 1_800.0, 15_600.0, 4_200.0)
    # Passage between the two island tips is 3 km wide in x and spans the
    # full 6 km north-south extent of the domain.
    ys = np.linspace(0.0, 6_000.0, 21)
    xs = np.linspace(0.0, 16_000.0, 41)
    xx, yy = np.meshgrid(xs, ys)
    elevation = np.flipud(-8.0 - 0.012 * xx - 0.004 * yy)
    open_boundaries = [
        np.array([[0.0, 0.0], [16_000.0, 0.0]]),
        np.array([[16_000.0, 6_000.0], [0.0, 6_000.0]]),
    ]
    return GeoData.from_planar(
        [(outer, [west_island, east_island])],
        open_boundaries=open_boundaries,
        elevation=elevation,
        elevation_bounds=(0.0, 0.0, 16_000.0, 6_000.0),
    )


@pytest.fixture(scope="session")
def sunda_geodata() -> GeoData:
    land = FIXTURE_DIR / "sunda_banten_land.geojson"
    bathy = FIXTURE_DIR / "sunda_banten_bathy.tif"
    assert land.exists(), f"missing fixture {land}"
    assert bathy.exists(), f"missing fixture {bathy}"
    return GeoData.from_files(SUNDA_BBOX, land, bathy)
