"""Smoke-test an installed oceanmesh_rs wheel across Python versions."""

from __future__ import annotations

import sys

import numpy as np
import oceanmesh_rs


def main() -> int:
    if len(sys.argv) > 1:
        expected = sys.argv[1].lstrip("v")
        assert oceanmesh_rs.__version__ == expected, (oceanmesh_rs.__version__, expected)
    outer = np.array([[0.0, 0.0], [1000.0, 0.0], [1000.0, 1000.0], [0.0, 1000.0]])
    geodata = oceanmesh_rs.GeoData.from_planar([(outer, [])])
    edgefx = oceanmesh_rs.EdgeFx(geodata, h0=250.0, max_el=500.0, grade=0.2)
    mesh = oceanmesh_rs.MeshGen(geodata, edgefx, max_iter=4, seed=1).generate()
    assert mesh.n_elements > 0
    assert mesh.validate().valid
    quality = mesh.quality()
    assert quality["min_area"] > 0.0
    assert quality["cfl_dt"] > 0.0
    print("wheel smoke ok", oceanmesh_rs.__version__, mesh.n_elements)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
