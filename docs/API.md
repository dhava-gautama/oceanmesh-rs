# oceanmesh-rs API reference (v0.1.0)

Conventions:

- All Rust/NumPy numerics operate on a local planar metric grid (metres).
- `GeoData` owns the projection between WGS84 lon/lat and metric coordinates.
- Bed elevation is stored as `z` in metres, **positive up** (negative below sea level). ADCIRC `fort.14` and SCHISM `.gr3` writers output depth = `-z`; `.2dm` and Gmsh store `z` directly.
- Mesh elements are 0-based counter-clockwise triangles. Nodestring node indices are 0-based; tags are `"open"` or `"land"`.

```python
from oceanmesh_rs import (
    EdgeFx, GeoData, Mesh, MeshGen, Nodestring, ValidationReport,
    dpoly, inpoly, limgrad, __version__,
)
```

## GeoData

```python
GeoData.from_files(
    bbox,                      # (lon_min, lat_min, lon_max, lat_max)
    land_path=None,            # polygon vector file readable by pyogrio/geopandas
    bathy_path=None,           # bed-elevation GeoTIFF (m, +up unless depth_positive_down)
    *,
    open_boundaries=None,      # explicit lon/lat polylines; default = water bbox edges
    projection=None,           # pyproj CRS; default local stereographic
    depth_positive_down=False,
    simplify_tolerance=0.0,    # simplify water polygon in degrees
    bathy_band=1,
    bathy_scale=1.0,
    bathy_offset=0.0,
    pinch_buffer=1e-7,         # degrees: removes sub-grid boundary pinches
) -> GeoData

GeoData.from_planar(
    polygons,                  # shapely polygons or [(exterior, [holes]), ...] in metres
    open_boundaries=None,      # list of (N,2) metric polylines
    *,
    elevation=None,            # 2D north-up (row 0 = north) bed elevation, +up
    elevation_bounds=None,     # (west, south, east, north); defaults to domain bbox
    depth_positive_down=False,
    projection=None,
) -> GeoData
```

Properties and methods:

| Member | Description |
| --- | --- |
| `bounds` | `(xmin, ymin, xmax, ymax)` in metres |
| `bbox_lonlat` | source geographic bbox or `None` |
| `projection` | projected CRS string or `None` for planar data |
| `polygons_m` | list of `(exterior, holes)` arrays in metres |
| `open_boundaries_m` | list of open-boundary polylines in metres |
| `polygons_flat`, `open_boundaries_flat` | flattened Python lists for the Rust boundary |
| `has_elevation` | whether source bathymetry is attached |
| `to_metric(points_lonlat)`, `to_lonlat(points_m)` | coordinate conversion |
| `sample_elevation(points_m, fill=np.nan)` | bilinear bed-elevation sample |
| `elevation_grid(grid)` | resample elevation onto a `_core.SizeGrid` |
| `from_arrays(...)` | alias for `from_planar` |

## EdgeFx

```python
EdgeFx(
    geodata,
    *,
    h0,                         # minimum target edge length (m), also default grid spacing
    max_el=None,                # maximum target edge length (m)
    dis=None,                   # h = h0 + dis * |shoreline distance|
    fs=None,                    # elements across medial-axis feature width; <0 = auto
    wl=None,                    # elements per M2 wavelength (needs bathymetry)
    slp=None,                   # elements per topographic length scale (needs bathymetry)
    ch=None,                    # channel aspect ratio (needs channels + bathymetry)
    min_el_ch=100.0,
    period=None,                # wave period (s); default M2 = 12.42 h
    grade=0.20,                 # maximum size-function gradient
    grid_spacing=None,          # SizeGrid spacing (m); default h0
    max_iter=0,                 # limgrad iteration cap; 0 = automatic
    dt=None,                    # optional timestep for CFL limiting (s)
    min_cr=0.0, max_cr=0.5,
    slope_smooth=2,
    channel_buffer=None,
    channels=None,              # list of (N,2) channel polylines in metres
    feature_grade=None,
    sanitize_fill=None,
)
```

If no size component is selected, the grid is constant `h0`. Components are combined by elementwise minimum, sanitized, clamped into `[h0, max_el]` (or `[h0, max observed]` when `max_el` is `None`), gradient-limited, then optionally CFL-limited.

| Member | Description |
| --- | --- |
| `grid` | underlying Rust `_core.SizeGrid` |
| `x`, `y`, `values` | coordinate axes and `(ny, nx)` size values (m) |
| `elevation` | `(ny, nx)` resampled bed elevation or `None` |
| `component_names`, `component(name)` | active component grids (`dis`, `wl`, `slp`, `fs`, `ch`) |
| `stats()` | `{"min", "max", "mean"}` in metres |
| `sample(points)`, `__call__(points)` | bilinear interpolation at `(N,2)` metric points |
| `blend(other, weight)` | linear blend on the same sizing grid |
| `nest_inside(nested, mask=None)` | replace sizes inside a nested domain/GeoData mask |
| `gradient_iterations` | iterations used by the gradient limiter |

## MeshGen

```python
MeshGen(
    geodata,
    edgefx=None,
    *,
    h=None,                     # constant edge length when edgefx is None
    max_iter=50,
    seed=20_191_201,
    boundary_margin=0.55,       # Poisson nodes kept this far from boundary (fraction of h)
    separation=0.72,            # initial interior separation fraction
    spring=0.85,                # force-equilibrium weight
    smoothing=0.28,             # Laplacian regularizer weight
    max_step=0.28,              # max displacement per iteration (fraction of h)
    tolerance=0.012,
    min_iterations=6,
    fill_factor=1.0,
    max_points=1_500_000,
    cleanup=True,
    validate_topology=True,
    title="oceanmesh-rs unstructured mesh",
)
mesh = meshgen.generate(title=None)   # alias: .run()
```

Generation stages:

1. Resample exterior/hole rings at local size spacing; merge sub-grid boundary slivers, remove acute needles/self-approaches, and drop sub-grid islands/gaps. The filter domain is built from the exact simplified rings used as CDT constraints.
2. Estimate the interior node count from water area and local sizing; place seedable adaptive Poisson-disk nodes (`SplitMix64`).
3. Repeat constrained Delaunay triangulation (`spade`), centroid-in-domain filtering, and damped spring + Laplacian relaxation until convergence.
4. Cleanup (orientation, degenerate/duplicate removal, low-valence cavity repair, sliver edge flips, quality-guarded Laplacian smoothing), assign open/land nodestrings from open-boundary polylines, validate topology, and interpolate source bathymetry onto nodes.

## Mesh

`Mesh` wraps `_core.Mesh` and exposes NumPy arrays whose buffers are handed off zero-copy from Rust.

| Member | Description |
| --- | --- |
| `nodes` | `(n, 2)` float64 coordinates in the mesh CRS (metres for projected meshes) |
| `x`, `y` | coordinate columns |
| `z` | `(n,)` float64 bed elevation (m, +up) |
| `elevation` | alias for `z` (positive up) |
| `depth` | bathymetry depth `-z` (positive down) |
| `crs` | current CRS string (`None` for planar meshes without a CRS) |
| `elements` | `(m, 3)` uint32 CCW triangle connectivity |
| `nodestrings` | list of `Nodestring(tag, nodes)` with `tag` in `{"open", "land"}` |
| `open_nodestrings`, `land_nodestrings` | filtered nodestring lists |
| `boundary_edges` | `(k, 2)` undirected boundary edges |
| `boundary_loops()` | list of ordered boundary loops |
| `n_nodes`, `n_elements`, `title` | mesh metadata (`title` is settable) |
| `total_area()` | sum of triangle areas (m²) |
| `quality(dt=None)` | dict: area stats, min/median/mean angles, min/median/mean quality, max aspect ratio, mean/max skewness, optional CFL min/max |
| `validate()` | `ValidationReport(valid, errors, n_boundary_edges, n_boundary_loops, n_components)` |
| `orient_ccw()` | fix clockwise triangles in place |
| `cleanup(smoothing_iterations=8, fix_low_valence=True, flip_slivers=True)` | cleanup report dict |
| `interpolate_bathymetry(edgefx_or_grid, fill=0.0)` | Rust-side interpolation from an elevation grid |
| `sample_bathymetry(geodata=None, fill=np.nan)` | sample source raster at mesh nodes |
| `assign_nodestrings(open_boundaries=None)` | re-tag boundary nodestrings |
| `set_nodestrings(items)` | replace nodestrings from `(tag, nodes)` pairs |
| `set_z(z)` | replace node bed elevations (positive up) |
| `set_depth(values, positive_down=True)` | set bathymetry from depths (positive down) or elevations (positive up) |
| `to_lonlat()` | copy reprojected to WGS84 longitude/latitude using `mesh.crs` |
| `reproject(dst_crs)` | copy reprojected from `mesh.crs` to any `pyproj` CRS |
| `copy()` | deep copy |
| `read(path, format=None)` | read `fort.14`, `.gr3`, `.2dm`, `.msh`, MIKE 21 `.mesh`, Triangle `.node`/`.ele`, FVCOM bundles |
| `write(path, format=None)` | infer format from extension (`fort.14`/`.14`, `.gr3`, `.2dm`, `.msh`, `.mesh`, `.node`, `.swan`/`.bnd`, `.obc`; pass `format="fvcom"`/`"triangle"` for prefixes) |
| `write_fort14`, `write_gr3`, `write_2dm`, `write_msh`, `write_swan_boundary` | existing model writers |
| `write_ugrid(path, *, positive_down=True, title=None, crs=None)` | CF/UGRID 1.0 NetCDF for Delft3D-FM, QGIS/MDAL, uxarray |
| `write_fvcom(prefix, *, positive_down=True)` | `<prefix>_grd.dat`, `<prefix>_dep.dat`, `<prefix>_obc.dat` |
| `write_mike21(path, *, positive_down=False)` | DHI MIKE 21 `.mesh` ASCII with boundary type codes 1 (land) / 2 (open) |
| `write_triangle(prefix, *, positive_down=True)` | Triangle `<prefix>.node` and `<prefix>.ele` (SWAN unstructured) |
| `write_ww3_obc(path)` | WAVEWATCH III `UGOBCFILE` open-boundary node lines |
| `to_xarray()`, `to_geodataframe(lonlat=True)`, `to_geojson(...)`, `to_geopackage(...)` | export helpers |
| `plot(...)`, `plot_quality(...)` | matplotlib diagnostics |

### Coordinate and bathymetry sign conventions

- Internal mesh storage: projected or lon/lat coordinates in `nodes`, bed elevation `z` positive up (negative below sea level).
- `Mesh.to_lonlat()` and `Mesh.reproject(dst_crs)` use `pyproj` (available with the `geo` extra); the `crs` attribute tracks the active coordinate system. Planar meshes built without a CRS raise `ValueError` for these methods.
- `Mesh.depth` is positive down (`-z`); `Mesh.elevation` is positive up (`z`). `Mesh.set_depth(values, positive_down=True)` converts explicitly.

| Format | Bathymetry column | Default sign | Override |
| --- | --- | --- | --- |
| `fort.14` (ADCIRC) | depth | positive down (`-z`) | fixed model convention |
| `.gr3` (SCHISM) | depth | positive down (`-z`) | fixed model convention |
| `.2dm` (SMS) | `z` | positive up (`z`) | fixed model convention |
| `.msh` (Gmsh/WW3/Thetis) | node `z` | positive up (`z`) | fixed model convention |
| UGRID `.nc` | `mesh2d_depth`, `mesh2d_bed_elevation`, `mesh2d_bathymetry` | positive down for `depth` + `bathymetry` | `write_ugrid(positive_down=False)` makes `bathymetry` positive up |
| FVCOM `_dep.dat` | `X Y depth` | positive down (`-z`) | `write_fvcom(positive_down=False)` writes elevation |
| MIKE 21 `.mesh` | node `z` | positive up (`z`) | `write_mike21(positive_down=True)` writes depth |
| Triangle `.node` | first node attribute | positive down (`-z`) | `write_triangle(positive_down=False)` writes elevation |

Format details:

- `fort.14`: legacy ADCIRC open/land boundary sections, grouped open-first then land; nodes numbered 1-based; depth = `-z`.
- `.gr3`: SCHISM node/element lines plus nodestring section; first node of an open nodestring is written negative; depth = `-z`.
- `.2dm`: `MESH2D`, `E3T`, `ND`, and `NS` lines; `NS` first node negative for open boundaries; elevation stored directly.
- `.msh`: Gmsh 2.2 ASCII; triangles in physical group `ocean`, boundary lines tagged `land_boundary` (physical 1) / `open_boundary` (physical 2); node/element records are compatible with WAVEWATCH III `READMSH`.
- `ww3obc`: comment header plus lines `element_index n_tags tag node_id` (`tag = 2`, 1-based node ids) for WAVEWATCH III `READMSHOBC`.
- `fvcom`: `Node Number = N` / `Cell Number = M` headers, 1-based nodes and triangles, `_dep.dat` with `X Y depth`, `_obc.dat` with `OBC Node Number = K` and lines `index node_id 1`.
- `mike21`: `[MESH]` (`version`, `node_count`, `element_count`, `boundary_count`), `[NODES]` (`id x y z`), `[ELEMENTS]` (`id n1 n2 n3`), `[BOUNDARIES]` (`id type n_nodes node...`, type 1 land / 2 open).
- `triangle`: `.node` header `N 2 1 1` with `id x y attr marker` (marker 1 open, 2 land, 0 interior); `.ele` header `M 3 0` with `id n1 n2 n3`.
- SWAN boundary export: comment header plus one row `x1 y1 x2 y2 n_nodes` per open nodestring.
- UGRID 1.0: `mesh2d` topology variable with `cf_role="mesh_topology"`, `topology_dimension=2`, node/face/edge coordinates, 0-based `mesh2d_face_nodes`/`mesh2d_edge_nodes`/`mesh2d_face_edges` connectivities, CRS variable (`grid_mapping="crs"`), and `mesh2d_depth` / `mesh2d_bed_elevation` / `mesh2d_bathymetry` node variables under `Conventions = "CF-1.8 UGRID-1.0"`.

## Top-level geometry helpers

```python
inpoly(points, polygons, parallel=True) -> np.ndarray[bool]
dpoly(points, polygons, parallel=True) -> np.ndarray[float64]
limgrad(x, y, h, grade, max_iter=0) -> np.ndarray[float64]
```

- `points`: `(N, 2)` float array.
- `polygons`: a `GeoData` instance or polygon specifications/shapely geometries; holes are supported; boundary points count as inside.
- `dpoly` returns negative distances inside water, positive outside, zero on the boundary.
- `limgrad` accepts `h` of shape `(len(y), len(x))`, returns the greatest grid function `<= h` satisfying `|Δh| <= grade × distance` on every adjacent cell edge.

## Plotting (`oceanmesh_rs.plotting`)

```python
plot_domain(geodata, ax=None, *, figsize=(9, 7), linewidth=1.0, title=None,
            save=None, show=False, dpi=150)
plot_size_function(edgefx, ax=None, *, figsize=(10, 7), cmap="viridis_r", log=True,
                   vmin=None, vmax=None, title=None, save=None, show=False, dpi=150)
plot_mesh(mesh, ax=None, *, color_by="z", cmap="viridis", show_boundaries=True,
          linewidth=0.25, figsize=(10, 8), title=None, colorbar=True,
          save=None, show=False, dpi=150)
plot_quality(mesh, ax=None, *, figsize=(11, 4), bins=40, save=None, show=False, dpi=150)
```

All functions return `(fig, ax)` and write a PNG when `save` is provided. `color_by` is `"z"`, `"quality"`, or `"min_angle"`.

## Exports (`oceanmesh_rs.export`)

```python
mesh_to_xarray(mesh) -> xarray.Dataset
mesh_to_geodataframe(mesh, lonlat=True) -> geopandas.GeoDataFrame
mesh_to_geojson(mesh, path, lonlat=True)
mesh_to_geopackage(mesh, path, layer="mesh", lonlat=True)
mesh_to_ugrid(mesh, path, *, positive_down=True, title=None, crs=None) -> None
```

The xarray dataset carries `x`, `y`, `z`, `element_node(element, vertex)`, `min_angle_deg(element)`, `quality(element)`, and optional `lon`/`lat` for geographic domains. GeoDataFrame exports include element polygons with `z_mean`, `min_angle_deg`, and `quality`.

## Rust and CLI

- `oceanmesh-core`: Rust crate documented via `cargo doc -p oceanmesh-core --open`; key modules `geometry`, `gradient`, `sizing`, `mesher`, `mesh`, `io`.
- `oceanmesh` CLI:

```text
oceanmesh generate <config.toml|config.json> [--out-dir DIR]
oceanmesh info <mesh> [--from FORMAT]
oceanmesh validate <mesh> [--from FORMAT]
oceanmesh convert <input> <output> [--from FORMAT] [--to FORMAT]
```

Formats: `fort14`/`14`/`adcirc`, `gr3`/`schism`, `2dm`/`sms`, `msh`/`gmsh`, `mesh`/`mike21`, `triangle`/`node`/`ele`, `fvcom`, `ww3obc`/`obc`, `swan` (SWAN boundary export is write-only). `convert --to fvcom` and `--to triangle` treat OUTPUT as a file prefix; `--to ww3obc` writes a single `.obc` file. CF/UGRID NetCDF is available through Python `Mesh.write_ugrid` (pure-Rust `oceanmesh-core` has no NetCDF dependency).

### `generate` config schema

Coordinates are planar metres. JSON and TOML share the same keys; unknown keys are rejected.

```toml
name = "annulus"                 # output file prefix (default "mesh")
title = "CLI annulus regression" # mesh title
h0 = 600.0                       # required, metres
max_el = 2400.0                  # optional upper bound
dis = 0.08                       # optional shoreline-distance growth
wl = 60.0                        # optional elements per M2 wavelength (needs elevation)
slp = 40.0                       # optional topographic slope sizing (needs elevation)
fs = 8.0                         # optional medial-axis feature sizing
grade = 0.20                     # gradient limit (default 0.20)
period = 44712.0                 # optional wave period (s); default M2
slope_smooth = 2
dt = 2.0                         # optional CFL timestep limiter (needs elevation)
min_cr = 0.0
max_cr = 0.5
seed = 7
max_iter = 12
max_points = 80000
cleanup = true
formats = ["fort14", "gr3", "2dm", "msh", "swan"]  # also: mesh, triangle, fvcom, ww3obc; default ["fort14", "gr3"]

# Bathymetry: either a constant elevation or a north-up 2-D elevation grid.
constant_elevation = -50.0
# elevation = [[-10.0, -11.0], [-12.0, -13.0]]   # row 0 = north
# elevation_bounds = [west, south, east, north]  # defaults to domain bbox

open_boundaries = [ [ [0.0, 0.0], [12000.0, 0.0] ] ]

[[polygons]]
exterior = [ [0.0, 0.0], [12000.0, 0.0], [12000.0, 12000.0], [0.0, 12000.0] ]
holes = [ [ [4000.0, 4000.0], [8000.0, 4000.0], [8000.0, 8000.0], [4000.0, 8000.0] ] ]
```

Outputs are written to `<out-dir>/<name>.fort.14`, `<name>.gr3`, `<name>.2dm`, `<name>.msh`, `<name>_open.swan`, `<name>.mesh`, `<name>.node`+`<name>.ele`, `<name>_grd.dat`+`<name>_dep.dat`+`<name>_obc.dat`, and `<name>.obc`. Generated meshes are validated before writing; the command prints node/element counts, min/median angles, and mean quality.

## License

MIT - see [`LICENSE`](../LICENSE).
