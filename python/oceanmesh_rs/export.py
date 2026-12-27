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


def mesh_to_ugrid(
    mesh: Mesh,
    path: str | Path,
    *,
    positive_down: bool = True,
    title: str | None = None,
    crs: str | None = None,
) -> None:
    """Write a CF-1.8 / UGRID-1.0 NetCDF mesh for Delft3D-FM, QGIS/MDAL, and uxarray.

    The file stores 2D triangular topology with node, face, and edge
    coordinates plus face-node, edge-node, and face-edge connectivities
    (0-based, ``start_index = 0``). Both ``mesh2d_depth`` (positive down) and
    ``mesh2d_bed_elevation`` (positive up) are written; ``positive_down``
    selects the sign convention of the ``mesh2d_bathymetry`` variable.

    Boundary nodestrings are stored as ``mesh2d_nodestring_nodes`` (0-based,
    -1 padded), ``mesh2d_nodestring_type`` (0 land / 1 open), and optionally
    ``mesh2d_nodestring_label`` (UTF-8 character variable) when any nodestring
    carries a label. Coordinates are written as stored on the mesh. Call ``mesh.to_lonlat()``
    or ``mesh.reproject(dst_crs)`` first to change the coordinate system; the
    CRS metadata is taken from ``crs`` or ``mesh.crs``.
    """
    try:
        import netCDF4
        from pyproj import CRS
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "UGRID export requires netCDF4 and pyproj: pip install 'oceanmesh-rs[geo]'"
        ) from exc

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    elems = np.asarray(mesh.elements, dtype=np.int32)
    n_nodes, n_faces = len(nodes), len(elems)

    edge_lookup: dict[tuple[int, int], int] = {}
    edge_nodes_list: list[tuple[int, int]] = []
    face_edges = np.empty((n_faces, 3), dtype=np.int32)
    for fi, tri in enumerate(elems):
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for edge_idx, (u, v) in enumerate(((a, b), (b, c), (c, a))):
            key = (u, v) if u < v else (v, u)
            idx = edge_lookup.get(key)
            if idx is None:
                idx = len(edge_nodes_list)
                edge_lookup[key] = idx
                edge_nodes_list.append(key)
            face_edges[fi, edge_idx] = idx
    edge_nodes = np.asarray(edge_nodes_list, dtype=np.int32).reshape(-1, 2)
    n_edges = len(edge_nodes)

    face_pts = nodes[elems]
    face_x = face_pts[:, :, 0].mean(axis=1)
    face_y = face_pts[:, :, 1].mean(axis=1)
    edge_pts = nodes[edge_nodes]
    edge_x = edge_pts[:, :, 0].mean(axis=1)
    edge_y = edge_pts[:, :, 1].mean(axis=1)

    crs_value = crs if crs is not None else mesh.crs
    crs_obj = CRS.from_user_input(crs_value) if crs_value is not None else None
    geographic = bool(crs_obj.is_geographic) if crs_obj is not None else False
    x_units = "degrees_east" if geographic else "m"
    y_units = "degrees_north" if geographic else "m"
    x_std = "longitude" if geographic else "projection_x_coordinate"
    y_std = "latitude" if geographic else "projection_y_coordinate"

    def set_attrs(var: Any, attrs: dict[str, Any]) -> None:
        for key, value in attrs.items():
            if isinstance(value, np.ndarray):
                var.setncattr(key, value)
                continue
            if isinstance(value, (np.floating, np.integer)):
                value = value.item()
            if isinstance(value, (int, float, str)):
                var.setncattr(key, value)

    with netCDF4.Dataset(path, "w", format="NETCDF4_CLASSIC") as ds:
        ds.Conventions = "CF-1.8 UGRID-1.0"
        ds.title = title if title is not None else mesh.title
        ds.source = "oceanmesh-rs"
        ds.mesh_topology = "mesh2d"
        ds.bathymetry_positive = "down" if positive_down else "up"
        ds.createDimension("nMesh2_node", n_nodes)
        ds.createDimension("nMesh2_face", n_faces)
        ds.createDimension("nMesh2_edge", n_edges)
        ds.createDimension("nMaxMesh2_face_nodes", 3)
        ds.createDimension("nMaxMesh2_face_edges", 3)
        ds.createDimension("Two", 2)

        nodestrings = [ns for ns in mesh.nodestrings if len(ns.nodes) >= 2]
        n_nodestrings = len(nodestrings)
        max_ns_nodes = max((len(ns.nodes) for ns in nodestrings), default=1)
        has_labels = any(ns.label for ns in nodestrings)
        max_label_bytes = max(
            (len(ns.label.encode("utf-8")) for ns in nodestrings if ns.label), default=1
        )
        if n_nodestrings > 0:
            ds.createDimension("nMesh2_nodestring", n_nodestrings)
            ds.createDimension("nMaxMesh2_nodestring_nodes", max_ns_nodes)
            if has_labels:
                ds.createDimension("label_strlen", max_label_bytes)

        topology = ds.createVariable("mesh2d", "i4")
        topology[...] = 0
        topo_attrs: dict[str, Any] = {
            "cf_role": "mesh_topology",
            "long_name": "Topology data of 2D unstructured mesh",
            "topology_dimension": np.int32(2),
            "node_coordinates": "mesh2d_node_x mesh2d_node_y",
            "edge_coordinates": "mesh2d_edge_x mesh2d_edge_y",
            "face_coordinates": "mesh2d_face_x mesh2d_face_y",
            "face_node_connectivity": "mesh2d_face_nodes",
            "edge_node_connectivity": "mesh2d_edge_nodes",
            "face_edge_connectivity": "mesh2d_face_edges",
            "face_dimension": "nMesh2_face",
            "edge_dimension": "nMesh2_edge",
            "node_dimension": "nMesh2_node",
            "start_index": np.int32(0),
        }
        if crs_obj is not None:
            topo_attrs["grid_mapping"] = "crs"
        if n_nodestrings > 0:
            topo_attrs["nodestring_node_connectivity"] = "mesh2d_nodestring_nodes"
            topo_attrs["nodestring_type"] = "mesh2d_nodestring_type"
            topo_attrs["nodestring_dimension"] = "nMesh2_nodestring"
            if has_labels:
                topo_attrs["nodestring_label"] = "mesh2d_nodestring_label"
        set_attrs(topology, topo_attrs)

        for name, data, dim, std, units, long_name in (
            (
                "mesh2d_node_x",
                nodes[:, 0],
                "nMesh2_node",
                x_std,
                x_units,
                "x coordinate of 2D mesh nodes",
            ),
            (
                "mesh2d_node_y",
                nodes[:, 1],
                "nMesh2_node",
                y_std,
                y_units,
                "y coordinate of 2D mesh nodes",
            ),
            (
                "mesh2d_face_x",
                face_x,
                "nMesh2_face",
                x_std,
                x_units,
                "x coordinate of 2D mesh faces",
            ),
            (
                "mesh2d_face_y",
                face_y,
                "nMesh2_face",
                y_std,
                y_units,
                "y coordinate of 2D mesh faces",
            ),
            (
                "mesh2d_edge_x",
                edge_x,
                "nMesh2_edge",
                x_std,
                x_units,
                "x coordinate of 2D mesh edges",
            ),
            (
                "mesh2d_edge_y",
                edge_y,
                "nMesh2_edge",
                y_std,
                y_units,
                "y coordinate of 2D mesh edges",
            ),
        ):
            var = ds.createVariable(name, "f8", (dim,))
            var[...] = np.asarray(data, dtype=np.float64)
            var.setncattr("standard_name", std)
            var.setncattr("long_name", long_name)
            var.setncattr("units", units)

        face_nodes = ds.createVariable(
            "mesh2d_face_nodes", "i4", ("nMesh2_face", "nMaxMesh2_face_nodes")
        )
        face_nodes[...] = elems
        set_attrs(
            face_nodes,
            {
                "cf_role": "face_node_connectivity",
                "long_name": "Vertex nodes of mesh faces (counter-clockwise, 0-based)",
                "start_index": np.int32(0),
            },
        )
        edge_nodes_var = ds.createVariable("mesh2d_edge_nodes", "i4", ("nMesh2_edge", "Two"))
        edge_nodes_var[...] = edge_nodes
        set_attrs(
            edge_nodes_var,
            {
                "cf_role": "edge_node_connectivity",
                "long_name": "End nodes of mesh edges (0-based)",
                "start_index": np.int32(0),
            },
        )
        face_edges_var = ds.createVariable(
            "mesh2d_face_edges", "i4", ("nMesh2_face", "nMaxMesh2_face_edges")
        )
        face_edges_var[...] = face_edges
        set_attrs(
            face_edges_var,
            {
                "cf_role": "face_edge_connectivity",
                "long_name": "Edge indices of mesh faces (counter-clockwise, 0-based)",
                "start_index": np.int32(0),
            },
        )

        elev = np.asarray(mesh.z, dtype=np.float64)
        depth = -elev
        bathy_vars = (
            (
                "mesh2d_depth",
                depth,
                "sea_floor_depth_below_geoid",
                "down",
                "bathymetry depth positive down",
            ),
            (
                "mesh2d_bed_elevation",
                elev,
                "altitude",
                "up",
                "bed elevation positive up",
            ),
            (
                "mesh2d_bathymetry",
                depth if positive_down else elev,
                "sea_floor_depth_below_geoid" if positive_down else "altitude",
                "down" if positive_down else "up",
                "bathymetry selected by positive_down",
            ),
        )
        for name, values, std, positive, long_name in bathy_vars:
            var = ds.createVariable(name, "f8", ("nMesh2_node",))
            var[...] = values
            set_attrs(
                var,
                {
                    "standard_name": std,
                    "long_name": long_name,
                    "units": "m",
                    "positive": positive,
                    "coordinates": "mesh2d_node_x mesh2d_node_y",
                },
            )
            if crs_obj is not None:
                var.setncattr("grid_mapping", "crs")

        if n_nodestrings > 0:
            ns_nodes = np.full((n_nodestrings, max_ns_nodes), -1, dtype=np.int32)
            ns_types = np.zeros(n_nodestrings, dtype=np.int32)
            for i, ns in enumerate(nodestrings):
                ids = np.asarray(ns.nodes, dtype=np.int32)
                ns_nodes[i, : len(ids)] = ids
                ns_types[i] = 1 if ns.tag == "open" else 0
            ns_nodes_var = ds.createVariable(
                "mesh2d_nodestring_nodes",
                "i4",
                ("nMesh2_nodestring", "nMaxMesh2_nodestring_nodes"),
                fill_value=-1,
            )
            ns_nodes_var[...] = ns_nodes
            set_attrs(
                ns_nodes_var,
                {
                    "long_name": "Node indices of boundary nodestrings (0-based, -1 padded)",
                    "start_index": np.int32(0),
                    "comment": "Boundary nodestrings as emitted for ADCIRC/SCHISM/MIKE 21 exports",
                },
            )
            ns_type_var = ds.createVariable("mesh2d_nodestring_type", "i4", ("nMesh2_nodestring",))
            ns_type_var[...] = ns_types
            set_attrs(
                ns_type_var,
                {
                    "long_name": "Boundary nodestring type code",
                    "flag_values": np.asarray([0, 1], dtype=np.int32),
                    "flag_meanings": "land open",
                },
            )
            if has_labels:
                label_arr = np.zeros((n_nodestrings, max_label_bytes), dtype="S1")
                for i, ns in enumerate(nodestrings):
                    encoded = (ns.label or "").encode("utf-8")
                    for j, byte in enumerate(encoded):
                        label_arr[i, j] = bytes([byte])
                label_var = ds.createVariable(
                    "mesh2d_nodestring_label",
                    "S1",
                    ("nMesh2_nodestring", "label_strlen"),
                )
                label_var[...] = label_arr
                set_attrs(
                    label_var,
                    {
                        "long_name": "Semantic label of each boundary nodestring",
                        "encoding": "utf-8",
                    },
                )

        if crs_obj is not None:
            crs_var = ds.createVariable("crs", "i4")
            crs_var[...] = 0
            cf_attrs: dict[str, Any] = {
                "long_name": "Coordinate reference system",
                "crs_wkt": crs_obj.to_wkt(),
            }
            epsg = crs_obj.to_epsg()
            if epsg is not None:
                cf_attrs["epsg_code"] = f"EPSG:{epsg}"
            for key, value in crs_obj.to_cf().items():
                if isinstance(value, (list, tuple)):
                    continue
                if isinstance(value, (bool, np.bool_)):
                    value = int(value)
                if isinstance(value, (int, float, str, np.integer, np.floating)):
                    cf_attrs[key] = value
            cf_attrs.setdefault(
                "grid_mapping_name", "latitude_longitude" if geographic else "unknown"
            )
            set_attrs(crs_var, cf_attrs)
