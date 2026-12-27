"""oceanmesh-rs: fast, pure-Rust unstructured coastal ocean mesh generation.

The public API follows the four OceanMesh2D stages: :class:`GeoData` →
:class:`EdgeFx` → :class:`MeshGen` → :class:`Mesh`.
"""

from ._core import __version__
from .edgefx import EdgeFx, RefinementZone
from .geodata import ConstraintLine, GeoData, OpenBoundary
from .geometry import dpoly, inpoly, limgrad
from .meshgen import MeshGen
from .msh import ConstraintGroup, Mesh, Nodestring, ValidationReport

__all__ = [
    "ConstraintGroup",
    "ConstraintLine",
    "EdgeFx",
    "GeoData",
    "Mesh",
    "MeshGen",
    "Nodestring",
    "OpenBoundary",
    "RefinementZone",
    "ValidationReport",
    "__version__",
    "dpoly",
    "inpoly",
    "limgrad",
]
