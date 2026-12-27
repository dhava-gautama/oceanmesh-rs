"""DistMesh-style mesh generation facade."""

from __future__ import annotations

from . import _core
from .edgefx import EdgeFx
from .geodata import GeoData
from .msh import Mesh


class MeshGen:
    """Generate an unstructured triangular mesh over a :class:`GeoData` domain."""

    def __init__(
        self,
        geodata: GeoData,
        edgefx: EdgeFx | None = None,
        *,
        h: float | None = None,
        max_iter: int = 50,
        seed: int = 20_191_201,
        boundary_margin: float = 0.55,
        separation: float = 0.72,
        spring: float = 0.85,
        smoothing: float = 0.28,
        max_step: float = 0.28,
        tolerance: float = 0.012,
        min_iterations: int = 6,
        fill_factor: float = 1.0,
        max_points: int = 1_500_000,
        cleanup: bool = True,
        validate_topology: bool = True,
        title: str = "oceanmesh-rs unstructured mesh",
    ) -> None:
        if edgefx is None and h is None:
            raise ValueError("MeshGen requires an EdgeFx or a constant edge length h")
        if edgefx is not None and not isinstance(edgefx, EdgeFx):
            raise TypeError("edgefx must be an EdgeFx instance")
        if edgefx is not None and edgefx.geodata is not geodata:
            raise ValueError("EdgeFx was built for a different GeoData instance")
        if h is not None and (not isinstance(h, (int, float)) or h <= 0):
            raise ValueError("h must be positive")
        self.geodata = geodata
        self.edgefx = edgefx
        self.h = None if h is None else float(h)
        self.max_iter = int(max_iter)
        self.seed = int(seed)
        self.boundary_margin = float(boundary_margin)
        self.separation = float(separation)
        self.spring = float(spring)
        self.smoothing = float(smoothing)
        self.max_step = float(max_step)
        self.tolerance = float(tolerance)
        self.min_iterations = int(min_iterations)
        self.fill_factor = float(fill_factor)
        self.max_points = int(max_points)
        self.cleanup = bool(cleanup)
        self.validate_topology = bool(validate_topology)
        self.title = title

    def generate(self, *, title: str | None = None) -> Mesh:
        """Run the constrained DistMesh pipeline and return a :class:`Mesh`."""
        scale_grid = None
        if self.edgefx is not None:
            scale_grid = self.edgefx._scale_grid
        elif self.geodata._has_geographic_projection() and self.h is not None:
            bounds = self.geodata.bounds
            span = max(bounds[2] - bounds[0], bounds[3] - bounds[1], 1.0)
            spacing = max(float(self.h), span / 100.0)
            base = _core.SizeGrid.from_bounds(*bounds, spacing)
            scale_grid = self.geodata.scale_factor_grid(base)
        inner = _core.generate_mesh(
            self.geodata.polygons_flat,
            self.geodata.open_boundaries_flat,
            constraints=self.geodata.constraints_flat,
            scale=scale_grid,
            size=None if self.edgefx is None else self.edgefx.grid,
            h=self.h,
            max_iter=self.max_iter,
            seed=self.seed,
            boundary_margin=self.boundary_margin,
            separation=self.separation,
            spring=self.spring,
            smoothing=self.smoothing,
            max_step=self.max_step,
            tolerance=self.tolerance,
            min_iterations=self.min_iterations,
            fill_factor=self.fill_factor,
            max_points=self.max_points,
            cleanup=self.cleanup,
            validate_topology=self.validate_topology,
            title=title if title is not None else self.title,
        )
        mesh = Mesh(inner, geodata=self.geodata, edgefx=self.edgefx)
        if self.geodata.has_elevation:
            mesh.sample_bathymetry(self.geodata)
        return mesh

    run = generate

    def __repr__(self) -> str:
        size = f"EdgeFx({self.edgefx})" if self.edgefx is not None else f"h={self.h}"
        return f"MeshGen({size}, seed={self.seed}, max_iter={self.max_iter})"
