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
    label: str | None = None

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


def _is_numeric_point(value: Any) -> bool:
    return (
        isinstance(value, (list, tuple, np.ndarray))
        and len(value) == 2
        and all(isinstance(v, (int, float, np.number)) and not isinstance(v, bool) for v in value)
    )


def _clip_polygon_specs(polygon: Any) -> list[tuple[np.ndarray, list[np.ndarray]]]:
    """Normalize clip polygon input into Shapely-style ``(exterior, holes)`` specs."""
    import json

    from .geodata import (
        _as_ring,
        _normalize_spec,
        _polygon_specs_from_shapely,
    )

    if isinstance(polygon, (str, bytes)):
        try:
            polygon = json.loads(polygon)
        except json.JSONDecodeError as exc:
            raise ValueError("clip polygon GeoJSON string is invalid") from exc
    if isinstance(polygon, dict):
        try:
            from shapely.geometry import shape
        except ImportError as exc:  # pragma: no cover
            raise ImportError("GeoJSON clip polygons require the 'geo' extra (shapely)") from exc
        gtype = str(polygon.get("type", ""))
        if gtype == "FeatureCollection":
            specs: list[tuple[np.ndarray, list[np.ndarray]]] = []
            for feature in polygon.get("features", []):
                specs.extend(_clip_polygon_specs(feature))
            return specs
        if gtype == "Feature":
            return _clip_polygon_specs(polygon.get("geometry"))
        return _clip_polygon_specs(shape(polygon))
    if hasattr(polygon, "geom_type"):
        specs = _polygon_specs_from_shapely(polygon)
        if not specs:
            raise ValueError("clip polygon contains no polygon area")
        return specs
    if isinstance(polygon, np.ndarray) and polygon.ndim == 2:
        return [(_as_ring(polygon), [])]
    if isinstance(polygon, (list, tuple)):
        if len(polygon) == 0:
            raise ValueError("clip polygon is empty")
        if all(_is_numeric_point(v) for v in polygon):
            return [(_as_ring(polygon), [])]
        if (
            len(polygon) == 2
            and isinstance(polygon[1], (list, tuple))
            and (len(polygon[1]) == 0 or not _is_numeric_point(polygon[1][0]))
        ):
            ext, holes = _normalize_spec(polygon)
            return [(ext, holes)]
        specs = []
        for item in polygon:
            specs.extend(_clip_polygon_specs(item))
        if not specs:
            raise ValueError("clip polygon contains no polygon area")
        return specs
    raise TypeError(f"unsupported clip polygon type: {type(polygon)!r}")


def _reproject_polygon_specs(
    specs: list[tuple[np.ndarray, list[np.ndarray]]],
    src_crs: Any,
    dst_crs: Any,
) -> list[tuple[np.ndarray, list[np.ndarray]]]:
    if dst_crs is None:
        raise ValueError(
            "Mesh has no CRS; cannot reproject clip polygon from crs=... "
            "(build from GeoData.from_files or pass Mesh(..., crs=...))"
        )
    try:
        from pyproj import CRS, Transformer
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "pyproj is required for Mesh.clip(..., crs=...); install oceanmesh-rs[geo]"
        ) from exc
    src = CRS.from_user_input(src_crs)
    dst = CRS.from_user_input(dst_crs)
    if src == dst:
        return specs
    transformer = Transformer.from_crs(src, dst, always_xy=True)

    def transform_ring(ring: np.ndarray) -> np.ndarray:
        x, y = transformer.transform(ring[:, 0], ring[:, 1])
        out = np.column_stack([x, y])
        if not np.isfinite(out).all():
            raise ValueError("clip polygon reprojection produced non-finite coordinates")
        return np.ascontiguousarray(out, dtype=np.float64)

    return [(transform_ring(ext), [transform_ring(hole) for hole in holes]) for ext, holes in specs]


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
                Nodestring(
                    tag=tag,
                    nodes=np.asarray(nodes, dtype=np.uint32),
                    label=None if label is None else str(label),
                )
                for tag, nodes, label in self._inner.nodestrings()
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
        projection = "NON-UTM"
        if self.crs:
            try:
                from pyproj import CRS
                from pyproj.enums import WktVersion

                crs = CRS.from_user_input(self.crs)
                if crs.is_geographic:
                    projection = "LONG/LAT"
                elif crs.is_projected:
                    epsg = crs.to_epsg()
                    if epsg is not None and 32601 <= epsg <= 32660:
                        projection = f"UTM-{epsg - 32600}"
                    else:
                        wkt = " ".join(crs.to_wkt(WktVersion.WKT1_ESRI).split())
                        if wkt.startswith("PROJCS["):
                            projection = wkt
            except (ImportError, TypeError, ValueError, RuntimeError):
                pass
        self._inner.write_mike21(str(path), bool(positive_down), projection)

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

    def optimize_fv(
        self,
        *,
        max_iter: int = 6,
        obtuse_angle_deg: float = 120.0,
        min_angle_deg: float = 20.0,
        smoothing: float = 0.25,
        flip_obtuse: bool = True,
        smooth_interior: bool = True,
    ) -> dict[str, Any]:
        """Deterministically reduce obtuse triangles and improve FV orthogonality.

        Interior non-constraint edges may be flipped and free interior nodes
        are shifted toward a centroid/circumcenter target. Boundary and PSLG
        constraint edges/vertices are locked; positive areas, 2-manifold
        topology, and fixed-seed determinism are preserved.
        """
        report = dict(
            self._inner.optimize_fv(
                int(max_iter),
                float(obtuse_angle_deg),
                float(min_angle_deg),
                float(smoothing),
                bool(flip_obtuse),
                bool(smooth_interior),
            )
        )
        self._invalidate()
        return report

    def clip(
        self,
        polygon: Any,
        *,
        crs: Any = None,
        validate: bool = True,
    ) -> Mesh:
        """Return a valid 2-manifold sub-mesh of elements inside ``polygon``.

        ``polygon`` may be a Shapely Polygon/MultiPolygon, GeoJSON
        geometry/Feature/FeatureCollection (dict or string), a coordinate ring
        array, or ``(exterior, holes)`` rings. When ``crs`` is provided the
        polygon is reprojected from that CRS into the mesh CRS. Elevation,
        constraint tags, and open/land nodestring labels are preserved; newly
        cut boundary segments are tagged as land.
        """
        specs = _clip_polygon_specs(polygon)
        if crs is not None:
            specs = _reproject_polygon_specs(specs, crs, self.crs)
        payload = [
            (
                np.asarray(ext, dtype=np.float64)[:, :2].ravel().tolist(),
                [np.asarray(h, dtype=np.float64)[:, :2].ravel().tolist() for h in holes],
            )
            for ext, holes in specs
        ]
        inner = self._inner.clip_to_domain(payload)
        clipped = Mesh(inner, geodata=self.geodata, edgefx=self.edgefx, crs=self.crs)
        if validate:
            report = clipped.validate()
            if not report.valid:
                raise ValueError("clipped mesh failed validation: " + "; ".join(report.errors))
        return clipped

    def sample_raster(
        self,
        source: Any,
        *,
        band: int = 1,
        scale: float = 1.0,
        offset: float = 0.0,
        positive_down: bool = False,
        resampling: str = "bilinear",
        target_resolution: float | None = None,
        max_pixels: int = 4_000_000,
        fill: float | str | None = "mean",
        crs: Any = None,
    ) -> np.ndarray:
        """Interpolate an external raster onto mesh nodes.

        ``source`` accepts the same multi-tile / directory / glob / VRT inputs
        as :meth:`GeoData.from_files`. Node coordinates are converted to
        WGS84 lon/lat using ``crs`` (defaults to ``mesh.crs``) before bilinear
        sampling. ``fill`` handles nodata: a numeric value, ``"mean"``,
        ``"median"``, or ``None`` (leave NaN).
        """
        from .geodata import _is_wgs84_crs, _sample_bilinear
        from .rasters import read_raster_mosaic

        source_crs = crs if crs is not None else self.crs
        if source_crs is not None and not _is_wgs84_crs(source_crs):
            try:
                from pyproj import CRS, Transformer
            except ImportError as exc:  # pragma: no cover
                raise ImportError(
                    "pyproj is required for Mesh.sample_raster(); install oceanmesh-rs[geo]"
                ) from exc
            transformer = Transformer.from_crs(
                CRS.from_user_input(source_crs), CRS.from_epsg(4326), always_xy=True
            )
            lon, lat = transformer.transform(self.x, self.y)
            lon = np.asarray(lon, dtype=np.float64)
            lat = np.asarray(lat, dtype=np.float64)
        else:
            lon = self.x.astype(np.float64, copy=False)
            lat = self.y.astype(np.float64, copy=False)
        lon_min = float(np.min(lon))
        lon_max = float(np.max(lon))
        lat_min = float(np.min(lat))
        lat_max = float(np.max(lat))
        if lon_max <= lon_min:
            lon_max = lon_min + 1e-9
        if lat_max <= lat_min:
            lat_max = lat_min + 1e-9
        mosaic = read_raster_mosaic(
            source,
            (lon_min, lat_min, lon_max, lat_max),
            target_resolution=target_resolution,
            max_pixels=max_pixels,
            band=band,
            positive_down=positive_down,
            scale=scale,
            offset=offset,
            resampling=resampling,
        )
        values = _sample_bilinear(
            mosaic.values,
            mosaic.bounds,
            lon,
            lat,
            fill=np.nan,
            pixel_centers=True,
        )
        if fill is None:
            return values
        if isinstance(fill, str):
            key = fill.lower()
            valid = values[np.isfinite(values)]
            if key == "mean":
                fallback = float(np.mean(valid)) if valid.size else 0.0
            elif key == "median":
                fallback = float(np.median(valid)) if valid.size else 0.0
            else:
                raise ValueError(f"unknown fill mode '{fill}' (use mean, median, or a number)")
            values = np.where(np.isfinite(values), values, fallback)
            return values
        return np.where(np.isfinite(values), values, float(fill))

    def explore(
        self,
        output_html: str | Path | None = None,
        *,
        title: str | None = None,
        max_elements: int | None = None,
    ) -> str:
        """Build a self-contained HTML diagnostic viewer for this mesh."""
        from .explore import mesh_to_html

        return mesh_to_html(self, output_html=output_html, title=title, max_elements=max_elements)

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
        if source.contour_level is None or source.contour_level <= 0.0:
            # Water-domain meshes must not carry positive land heights on wet
            # nodes from shoreline blending; overland wetting/drying domains
            # (contour_level > 0) keep their positive elevations.
            z = np.minimum(z, 0.0)
        self.set_z(z)

    def assign_nodestrings(
        self,
        open_boundaries: Any | None = None,
        *,
        labels: list[str | None] | None = None,
    ) -> None:
        if isinstance(open_boundaries, GeoData):
            lines = open_boundaries.open_boundaries_flat
            if labels is None:
                labels = open_boundaries.open_boundary_labels
        elif open_boundaries is None and self.geodata is not None:
            lines = self.geodata.open_boundaries_flat
            if labels is None:
                labels = self.geodata.open_boundary_labels
        elif open_boundaries is None:
            lines = []
        else:
            lines = [
                np.asarray(line, dtype=np.float64).reshape(-1).tolist() for line in open_boundaries
            ]
        if labels is None:
            labels = [None] * len(lines)
        self._inner.assign_nodestrings(lines, [None if v is None else str(v) for v in labels])
        self._nodestrings = None

    def set_nodestrings(
        self,
        nodestrings: list[Nodestring] | list[tuple[Any, ...]],
    ) -> None:
        payload: list[tuple[str, list[int], str | None]] = []
        for item in nodestrings:
            if isinstance(item, Nodestring):
                payload.append((item.tag, [int(v) for v in item.nodes], item.label))
            elif len(item) == 2:
                tag, nodes = item
                payload.append((str(tag), [int(v) for v in nodes], None))
            else:
                tag, nodes, label = item
                payload.append(
                    (str(tag), [int(v) for v in nodes], None if label is None else str(label))
                )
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
        """Return mesh diagnostics; obtuse angles are >90°, severe angles >120°.

        The dictionary includes ``obtuse_count``/``obtuse_fraction`` and
        ``severely_obtuse_count``/``severely_obtuse_fraction``.
        """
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
