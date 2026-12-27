"""Ergonomic Python mesh wrapper backed by Rust/NumPy buffers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import _core
from .edgefx import EdgeFx
from .geodata import GeoData


@dataclass(frozen=True)
class Nodestring:
    """A tagged boundary nodestring (0-based node indices)."""

    tag: str
    nodes: np.ndarray

    def __len__(self) -> int:
        return int(len(self.nodes))


@dataclass(frozen=True)
class ConstraintGroup:
    """A tagged internal hard-constraint polyline present in the mesh."""

    tag: str
    nodes: np.ndarray
    closed: bool = False


@dataclass
class ValidationReport:
    valid: bool
    errors: list[str]
    n_boundary_edges: int
    n_boundary_loops: int
    n_components: int


class Mesh:
    """Unstructured triangular mesh in projected metres.

    Nodes and elements are exposed as NumPy arrays whose buffers are owned by
    the arrays after a zero-copy handoff from the Rust mesh buffers.
    """

    def __init__(
        self,
        inner: _core.Mesh,
        geodata: GeoData | None = None,
        edgefx: EdgeFx | None = None,
        crs: str | None = None,
    ) -> None:
        self._inner = inner
        self.geodata = geodata
        self.edgefx = edgefx
        if crs is None and geodata is not None:
            crs = geodata.projection
        self.crs: str | None = crs
        self._nodes: np.ndarray | None = None
        self._elements: np.ndarray | None = None
        self._z: np.ndarray | None = None
        self._nodestrings: list[Nodestring] | None = None
        self._constraint_groups: list[ConstraintGroup] | None = None

    # ------------------------------------------------------------------ arrays
    @property
    def nodes(self) -> np.ndarray:
        if self._nodes is None:
            self._nodes = np.asarray(self._inner.nodes_flat(), dtype=np.float64).reshape(-1, 2)
        return self._nodes

    @property
    def x(self) -> np.ndarray:
        return self.nodes[:, 0]

    @property
    def y(self) -> np.ndarray:
        return self.nodes[:, 1]

    @property
    def elements(self) -> np.ndarray:
        if self._elements is None:
            self._elements = np.asarray(self._inner.elements_flat(), dtype=np.uint32).reshape(-1, 3)
        return self._elements

    @property
    def z(self) -> np.ndarray:
        if self._z is None:
            self._z = np.asarray(self._inner.z(), dtype=np.float64)
        return self._z

    @property
    def nodestrings(self) -> list[Nodestring]:
        if self._nodestrings is None:
            self._nodestrings = [
                Nodestring(tag=tag, nodes=np.asarray(nodes, dtype=np.uint32))
                for tag, nodes in self._inner.nodestrings()
            ]
        return self._nodestrings

    @property
    def constraint_groups(self) -> list[ConstraintGroup]:
        if self._constraint_groups is None:
            self._constraint_groups = [
                ConstraintGroup(
                    tag=str(tag),
                    nodes=np.asarray(nodes, dtype=np.uint32),
                    closed=bool(closed),
                )
                for tag, nodes, closed in self._inner.constraint_groups()
            ]
        return self._constraint_groups

    @property
    def constraint_edges(self) -> np.ndarray:
        edges: list[tuple[int, int]] = []
        for group in self.constraint_groups:
            nodes = [int(v) for v in group.nodes]
            for a, b in zip(nodes, nodes[1:], strict=False):
                edges.append((min(a, b), max(a, b)))
            if group.closed and len(nodes) > 1:
                a, b = nodes[-1], nodes[0]
                edges.append((min(a, b), max(a, b)))
        if not edges:
            return np.empty((0, 2), dtype=np.uint32)
        unique = sorted(set(edges))
        return np.asarray(unique, dtype=np.uint32)

    @property
    def open_nodestrings(self) -> list[Nodestring]:
        return [ns for ns in self.nodestrings if ns.tag == "open"]

    @property
    def land_nodestrings(self) -> list[Nodestring]:
        return [ns for ns in self.nodestrings if ns.tag == "land"]

    @property
    def title(self) -> str:
        return str(self._inner.title)

    @title.setter
    def title(self, value: str) -> None:
        self._inner.title = value

    @property
    def n_nodes(self) -> int:
        return int(self._inner.n_nodes)

    @property
    def n_elements(self) -> int:
        return int(self._inner.n_elements)

    def _invalidate(self) -> None:
        self._nodes = None
        self._elements = None
        self._z = None
        self._nodestrings = None
        self._constraint_groups = None

    def copy(self) -> Mesh:
        return Mesh(self._inner.copy(), geodata=self.geodata, edgefx=self.edgefx, crs=self.crs)

    @property
    def elevation(self) -> np.ndarray:
        """Bed elevation in metres, positive up (alias for ``z``)."""
        return self.z

    @property
    def depth(self) -> np.ndarray:
        """Bathymetry depth in metres, positive down (``-z``)."""
        return -self.z

    def total_area(self) -> float:
        return float(self._inner.total_area())

    # -------------------------------------------------------------------- I/O
    @classmethod
    def read(cls, path: str | Path, format: str | None = None) -> Mesh:
        return cls(_core.Mesh.read(str(path), format))

    def write(self, path: str | Path, format: str | None = None) -> None:
        self._inner.write(str(path), format)

    def write_fort14(self, path: str | Path) -> None:
        self._inner.write_fort14(str(path))

    def write_gr3(self, path: str | Path) -> None:
        self._inner.write_gr3(str(path))

    def write_2dm(self, path: str | Path) -> None:
        self._inner.write_2dm(str(path))

    def write_msh(self, path: str | Path) -> None:
        self._inner.write_msh(str(path))

    def write_swan_boundary(self, path: str | Path) -> None:
        self._inner.write_swan_boundary(str(path))

    def write_fvcom(self, prefix: str | Path, *, positive_down: bool = True) -> None:
        """Write ``*_grd.dat``, ``*_dep.dat``, and ``*_obc.dat``.

        ``prefix`` is used as the FVCOM case prefix. FVCOM expects depths
        positive down, so ``positive_down=True`` writes ``-z`` in ``_dep.dat``.
        """
        self._inner.write_fvcom(str(prefix), bool(positive_down))

    def write_mike21(self, path: str | Path, *, positive_down: bool = False) -> None:
        """Write DHI MIKE 21 ``.mesh`` ASCII with land/open boundary codes.

        Nodes store bed elevation (positive up) by default; pass
        ``positive_down=True`` to write positive-down depths instead.
        """
        self._inner.write_mike21(str(path), bool(positive_down))

    def write_triangle(self, prefix: str | Path, *, positive_down: bool = True) -> None:
        """Write Triangle ``.node`` and ``.ele`` files for unstructured SWAN.

        The node attribute is depth positive down by default; pass
        ``positive_down=False`` to write bed elevation instead.
        """
        self._inner.write_triangle(str(prefix), bool(positive_down))

    def write_ww3_obc(self, path: str | Path) -> None:
        """Write a WAVEWATCH III open-boundary node file (``UGOBCFILE``)."""
        self._inner.write_ww3_obc(str(path))

    def write_ugrid(
        self,
        path: str | Path,
        *,
        positive_down: bool = True,
        title: str | None = None,
        crs: str | None = None,
    ) -> None:
        """Write CF/UGRID 1.0 NetCDF topology with node/face/edge connectivity."""
        from .export import mesh_to_ugrid

        mesh_to_ugrid(self, path, positive_down=positive_down, title=title, crs=crs)

    # ------------------------------------------------------------- operations
    def orient_ccw(self) -> int:
        flipped = int(self._inner.orient_ccw())
        self._invalidate()
        return flipped

    def cleanup(
        self,
        smoothing_iterations: int = 8,
        fix_low_valence: bool = True,
        flip_slivers: bool = True,
    ) -> dict[str, int]:
        values = self._inner.cleanup(smoothing_iterations, fix_low_valence, flip_slivers)
        self._invalidate()
        return {
            "removed_degenerate": int(values[0]),
            "merged_vertices": int(values[1]),
            "removed_low_valence": int(values[2]),
            "flipped_edges": int(values[3]),
            "smoothed_moves": int(values[4]),
        }

    def set_z(self, z: Any) -> None:
        arr = np.asarray(z, dtype=np.float64)
        if arr.shape != (self.n_nodes,):
            raise ValueError(f"z must have shape ({self.n_nodes},)")
        self._inner.set_z(arr)
        self._z = None

    def set_depth(self, values: Any, *, positive_down: bool = True) -> None:
        """Set bathymetry from depths (positive down) or elevations (positive up)."""
        arr = np.asarray(values, dtype=np.float64)
        if arr.shape != (self.n_nodes,):
            raise ValueError(f"bathymetry must have shape ({self.n_nodes},)")
        self.set_z(-arr if positive_down else arr)

    def _with_nodes(self, nodes: np.ndarray, crs: str | None) -> Mesh:
        inner = self._inner.copy()
        inner.set_nodes(np.ascontiguousarray(nodes, dtype=np.float64))
        return Mesh(inner, geodata=self.geodata, edgefx=self.edgefx, crs=crs)

    def to_lonlat(self) -> Mesh:
        """Return a copy of the mesh with WGS84 longitude/latitude coordinates."""
        if self.crs is None:
            raise ValueError(
                "Mesh has no CRS; build it from GeoData.from_files or pass a CRS explicitly"
            )
        try:
            from pyproj import CRS, Transformer
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "pyproj is required for Mesh.to_lonlat(); install oceanmesh-rs[geo]"
            ) from exc
        dst = CRS.from_epsg(4326)
        src = CRS.from_user_input(self.crs)
        if src == dst:
            return self._with_nodes(self.nodes.copy(), "EPSG:4326")
        transformer = Transformer.from_crs(src, dst, always_xy=True)
        lon, lat = transformer.transform(self.x, self.y)
        return self._with_nodes(np.column_stack([lon, lat]), "EPSG:4326")

    def reproject(self, dst_crs: Any) -> Mesh:
        """Return a copy reprojected from the mesh CRS to ``dst_crs``."""
        if self.crs is None:
            raise ValueError(
                "Mesh has no source CRS; build it from GeoData.from_files or pass a CRS explicitly"
            )
        try:
            from pyproj import CRS, Transformer
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "pyproj is required for Mesh.reproject(); install oceanmesh-rs[geo]"
            ) from exc
        src = CRS.from_user_input(self.crs)
        dst = CRS.from_user_input(dst_crs)
        if src == dst:
            return self._with_nodes(self.nodes.copy(), dst.to_string())
        transformer = Transformer.from_crs(src, dst, always_xy=True)
        x, y = transformer.transform(self.x, self.y)
        return self._with_nodes(np.column_stack([x, y]), dst.to_string())

    def smooth_bathymetry(
        self,
        max_rx0: float = 0.2,
        max_iter: int = 50,
        preserve_boundary: bool = False,
    ) -> dict[str, Any]:
        """Deterministically smooth wet bathymetry to satisfy ``rx0 <= max_rx0``.

        Only ``z`` values change; node coordinates, elements, and nodestrings
        are untouched. Dry nodes (``z >= 0``) are preserved.
        """
        report = dict(
            self._inner.smooth_bathymetry(float(max_rx0), int(max_iter), bool(preserve_boundary))
        )
        self._z = None
        return report

    def interpolate_bathymetry(self, elevation: EdgeFx | _core.SizeGrid, fill: float = 0.0) -> None:
        if isinstance(elevation, EdgeFx):
            grid = elevation._elev_grid
            if grid is None:
                raise ValueError("EdgeFx has no bathymetry grid")
        elif hasattr(elevation, "interpolate") and hasattr(elevation, "values"):
            grid = elevation
        else:
            raise TypeError("elevation must be an EdgeFx with bathymetry or a core SizeGrid")
        self._inner.interpolate_bathymetry(grid, float(fill))
        self._z = None

    def sample_bathymetry(self, geodata: GeoData | None = None, fill: float = np.nan) -> None:
        source = geodata if geodata is not None else self.geodata
        if source is None:
            raise ValueError("no GeoData available for bathymetry sampling")
        z = source.sample_elevation(self.nodes, fill=fill)
        if not np.isfinite(z).all():
            finite = z[np.isfinite(z)]
            fallback = float(np.mean(finite)) if len(finite) else 0.0
            z = np.where(np.isfinite(z), z, fallback)
        self.set_z(z)

    def assign_nodestrings(self, open_boundaries: Any | None = None) -> None:
        if isinstance(open_boundaries, GeoData):
            lines = open_boundaries.open_boundaries_flat
        elif open_boundaries is None:
            lines = self.geodata.open_boundaries_flat if self.geodata is not None else []
        else:
            lines = [
                np.asarray(line, dtype=np.float64).reshape(-1).tolist() for line in open_boundaries
            ]
        self._inner.assign_nodestrings(lines)
        self._nodestrings = None

    def set_nodestrings(self, nodestrings: list[Nodestring] | list[tuple[str, Any]]) -> None:
        payload: list[tuple[str, list[int]]] = []
        for item in nodestrings:
            if isinstance(item, Nodestring):
                payload.append((item.tag, [int(v) for v in item.nodes]))
            else:
                tag, nodes = item
                payload.append((str(tag), [int(v) for v in nodes]))
        self._inner.set_nodestrings(payload)
        self._nodestrings = None

    def boundary_loops(self) -> list[np.ndarray]:
        return [np.asarray(loop, dtype=np.uint32) for loop in self._inner.boundary_loops()]

    @property
    def boundary_edges(self) -> np.ndarray:
        return np.asarray(self._inner.boundary_edges_flat(), dtype=np.uint32).reshape(-1, 2)

    def validate(self) -> ValidationReport:
        valid, errors, edges, loops, comps = self._inner.validate()
        return ValidationReport(
            valid=bool(valid),
            errors=[str(e) for e in errors],
            n_boundary_edges=int(edges),
            n_boundary_loops=int(loops),
            n_components=int(comps),
        )

    def quality(self, dt: float | None = None) -> dict[str, Any]:
        return dict(self._inner.quality(dt))

    # --------------------------------------------------------------- exports
    def to_xarray(self) -> Any:
        from .export import mesh_to_xarray

        return mesh_to_xarray(self)

    def to_geodataframe(self, lonlat: bool = True) -> Any:
        from .export import mesh_to_geodataframe

        return mesh_to_geodataframe(self, lonlat=lonlat)

    def to_geojson(self, path: str | Path, lonlat: bool = True) -> None:
        from .export import mesh_to_geojson

        mesh_to_geojson(self, path, lonlat=lonlat)

    def to_geopackage(self, path: str | Path, layer: str = "mesh", lonlat: bool = True) -> None:
        from .export import mesh_to_geopackage

        mesh_to_geopackage(self, path, layer=layer, lonlat=lonlat)

    # --------------------------------------------------------------- plotting
    def plot(self, **kwargs: Any) -> Any:
        from .plotting import plot_mesh

        return plot_mesh(self, **kwargs)

    def plot_quality(self, **kwargs: Any) -> Any:
        from .plotting import plot_quality

        return plot_quality(self, **kwargs)

    def __repr__(self) -> str:
        return (
            f"Mesh(nodes={self.n_nodes}, elements={self.n_elements}, "
            f"nodestrings={len(self.nodestrings)})"
        )
