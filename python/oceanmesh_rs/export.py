"""Export helpers for xarray, GeoJSON, and GeoPackage."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .msh import Mesh


def _triangle_metrics(mesh: Mesh) -> tuple[np.ndarray, np.ndarray]:
    pts = mesh.nodes
    tri = pts[mesh.elements.astype(np.int64)]
    a = tri[:, 0]
    b = tri[:, 1]
    c = tri[:, 2]
    area = 0.5 * np.abs(
        (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    )
    ab = b - a
    bc = c - b
    ca = a - c
    denom = np.maximum(
        np.sum(ab * ab, axis=1) + np.sum(bc * bc, axis=1) + np.sum(ca * ca, axis=1), 1e-30
    )
    quality = 4.0 * np.sqrt(3.0) * area / denom
    angles = []
    for u, v in ((ab, -ca), (-ab, bc), (-bc, ca)):
        nu = np.maximum(np.linalg.norm(u, axis=1), 1e-30)
        nv = np.maximum(np.linalg.norm(v, axis=1), 1e-30)
        cosang = np.clip(np.sum(u * v, axis=1) / (nu * nv), -1.0, 1.0)
        angles.append(np.degrees(np.arccos(cosang)))
    min_angle = np.minimum(np.minimum(angles[0], angles[1]), angles[2])
    return min_angle, quality


def mesh_to_xarray(mesh: Mesh) -> Any:
    """Return an ``xarray.Dataset`` with node/element arrays and diagnostics."""
    try:
        import xarray as xr
    except ImportError as exc:  # pragma: no cover
        raise ImportError("xarray is required for Mesh.to_xarray()") from exc
    min_angle, quality = _triangle_metrics(mesh)
    data_vars: dict[str, Any] = {
        "x": ("node", mesh.x),
        "y": ("node", mesh.y),
        "z": ("node", mesh.z),
        "element_node": (("element", "vertex"), mesh.elements.astype(np.int64)),
        "min_angle_deg": ("element", min_angle),
        "quality": ("element", quality),
    }
    if mesh.geodata is not None and mesh.geodata.bbox_lonlat is not None:
        lonlat = mesh.geodata.to_lonlat(mesh.nodes)
        data_vars["lon"] = ("node", lonlat[:, 0])
        data_vars["lat"] = ("node", lonlat[:, 1])
    ds = xr.Dataset(
        data_vars,
        coords={
            "node": np.arange(mesh.n_nodes, dtype=np.int64),
            "element": np.arange(mesh.n_elements, dtype=np.int64),
            "vertex": np.arange(3, dtype=np.int64),
        },
        attrs={
            "title": mesh.title,
            "n_nodes": mesh.n_nodes,
            "n_elements": mesh.n_elements,
            "crs": mesh.geodata.projection if mesh.geodata is not None else "planar",
        },
    )
    return ds


def mesh_to_geodataframe(mesh: Mesh, lonlat: bool = True) -> Any:
    """Build a GeoDataFrame of mesh triangles (properties + geometry)."""
    try:
        import geopandas as gpd
        import pandas as pd
        from shapely.geometry import Polygon
    except ImportError as exc:  # pragma: no cover
        raise ImportError("geopandas/pandas/shapely are required for GeoDataFrame export") from exc
    if lonlat and mesh.geodata is not None and mesh.geodata.bbox_lonlat is not None:
        coords = mesh.geodata.to_lonlat(mesh.nodes)
        crs: Any = "EPSG:4326"
    else:
        coords = mesh.nodes
        crs = mesh.geodata.projection if mesh.geodata is not None else None
    elems = mesh.elements.astype(np.int64)
    geometry = [Polygon(coords[tri]) for tri in elems]
    min_angle, quality = _triangle_metrics(mesh)
    tri_z = mesh.z[elems].mean(axis=1)
    df = pd.DataFrame(
        {
            "element_id": np.arange(mesh.n_elements, dtype=np.int64),
            "z_mean": tri_z,
            "min_angle_deg": min_angle,
            "quality": quality,
            "geometry": geometry,
        }
    )
    return gpd.GeoDataFrame(df, geometry="geometry", crs=crs)


def mesh_to_geojson(mesh: Mesh, path: str | Path, lonlat: bool = True) -> None:
    gdf = mesh_to_geodataframe(mesh, lonlat=lonlat)
    gdf.to_file(Path(path), driver="GeoJSON")


def mesh_to_geopackage(
    mesh: Mesh, path: str | Path, layer: str = "mesh", lonlat: bool = True
) -> None:
    gdf = mesh_to_geodataframe(mesh, lonlat=lonlat)
    gdf.to_file(Path(path), layer=layer, driver="GPKG")
