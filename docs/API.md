# oceanmesh-rs API reference (v0.3.0)

Conventions:

- All Rust/NumPy numerics operate on a local planar metric grid (metres).
- `GeoData` owns the projection between WGS84 lon/lat and metric coordinates.
- Bed elevation is stored as `z` in metres, **positive up** (negative below sea level). ADCIRC `fort.14` and SCHISM `.gr3` writers output depth = `-z`; `.2dm` and Gmsh store `z` directly.
- Mesh elements are 0-based counter-clockwise triangles. Nodestring node indices are 0-based; tags are `"open"` or `"land"`.

```python
from oceanmesh_rs import (
    ConstraintGroup, ConstraintLine, EdgeFx, GeoData, Mesh, MeshGen,
    Nodestring, OpenBoundary, RefinementZone, ValidationReport, dpoly,
    inpoly, limgrad, __version__,
)
```

## GeoData

```python
GeoData.from_files(
    bbox,                      # (lon_min, lat_min, lon_max, lat_max)
    land_path=None,            # polygon vector file readable by pyogrio/geopandas
    bathy_path=None,           # offshore bathymetry raster (m, +up unless depth_positive_down)
    *,
    topo_path=None,            # high-res topo/topobathy raster (GeoTIFF, dir, glob, list, .vrt)
    contour_level=None,        # if set, water/inundation domain = blended elevation <= contour_level
    topo_positive_down=False,
    topo_scale=1.0,
    topo_offset=0.0,
    raster_resolution=None,    # regional working grid spacing (deg); auto <= max_raster_pixels
    raster_windows=None,       # finer local windows: dicts {bbox, resolution, [topo_path, bathy_path, simplify_tolerance]}
    max_raster_pixels=4_000_000,
    blend_level=0.0,           # topobathy smoothstep centre (m elevation)
    blend_half_width=2.0,      # topobathy smoothstep half-width (m)
    contour_min_area=0.0,      # drop contour polygons smaller than this lon/lat area (deg²)
    open_boundaries=None,      # OpenBoundary/dict/(geometry,label)/lonlat lines; default = water bbox edges
    constraints=None,          # internal hard-constraint polylines (lon/lat, optional tags/crs)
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
    open_boundaries=None,      # list of metric polylines or labeled OpenBoundary items
    *,
    elevation=None,            # 2D north-up (row 0 = north) bed elevation, +up
    elevation_bounds=None,     # (west, south, east, north); defaults to domain bbox
    depth_positive_down=False,
    projection=None,
    constraints=None,          # metric or auto-CRS hard-constraint polylines (optional tags/crs)
) -> GeoData
```

``bathy_path`` and ``topo_path`` accept a single GeoTIFF/VRT, a directory of tiles, a glob, or a list of paths. Reads are windowed per tile with overview decimation; coarser sources fill the grid first and finer sources overwrite overlaps (for example DEMNAS over BATNAS in the intertidal/nearshore band). When ``contour_level`` is set, ``land_path`` is not used and the domain is extracted as the region where the blended elevation is ``<= contour_level`` (``0.0`` m for shoreline/port domains, ``+10.0`` m for overland wetting/drying). ``topo_path`` and ``bathy_path`` are merged so topographic sea-fill (``0.0`` / near-zero) never overwrites valid negative bathymetry, while coarse positive bathy land-bleed cannot turn DEMNAS water into land; above ``blend_level`` a one-sided smoothstep over ``blend_half_width`` blends into positive topographic heights. Nodata in either source falls back to the other.

``raster_windows`` accepts one or more local refinement windows as dicts with ``bbox``, ``resolution``, and optional ``topo_path``/``bathy_path`` overrides and ``simplify_tolerance`` (or ``(bbox, resolution)`` tuples). Windows are read/blended independently inside ``max_raster_pixels``; contour extraction replaces the coarse domain inside each window with the fine contour, and node elevation sampling selects the finest window covering a point before falling back to the regional mosaic. This supports e.g. ``0.0001°`` (~11 m) port/channel working resolution inside a large regional box while keeping the regional grid coarse. Hybrid ``land_path`` (vector coastline) + ``topo_path``/``bathy_path`` domains are supported too; wet-domain mesh nodes are clamped to ``z <= 0.0`` when ``contour_level`` is ``None`` or ``<= 0.0``, while explicit wetting/drying domains (``contour_level > 0``) retain positive overland elevations.

``constraints`` accepts internal hard-constraint polylines as NumPy ``(n, 2)`` arrays, Shapely geometries, GeoJSON strings/dicts, ``ConstraintLine(points, tag="constraint", crs=None)`` objects, or dicts with ``geometry``, ``tag``/``group``, and optional ``crs``. In ``from_files`` coordinates default to WGS84 lon/lat and are projected with the domain CRS; if a constraint supplies a non-WGS84 ``crs`` it is reprojected from that CRS. In ``from_planar`` constraints are metric unless a ``crs`` is supplied together with ``projection=...``. Constraint polylines must lie strictly inside the water domain and cannot intersect each other, the domain boundary, or themselves; closed rings are detected when the first point is repeated at the end.

``open_boundaries`` accepts polylines, ``OpenBoundary(geometry, label=None, crs=None)`` objects, dicts with ``geometry``/``label``/``crs`` (including GeoJSON Features), Shapely geometries, or ``(geometry, label)`` tuples. In ``from_files`` explicit open boundaries are intersected with the water-domain boundary so projected segments match the meshed boundary exactly, and each segment keeps its ``label`` (for example ``south_sunda_strait``, ``north_java_sea``).

Properties and methods:

| Member | Description |
| --- | --- |
| `bounds` | `(xmin, ymin, xmax, ymax)` in metres |
| `bbox_lonlat` | source geographic bbox or `None` |
| `projection` | projected CRS string or `None` for planar data |
| `polygons_m` | list of `(exterior, holes)` arrays in metres |
| `open_boundaries_m`, `open_boundary_labels` | open-boundary polylines in metres and aligned optional labels |
| `open_boundaries_named` | list of `OpenBoundary(geometry, label)` copies |
| `polygons_flat`, `open_boundaries_flat` | flattened Python lists for the Rust boundary |
| `constraints`, `constraints_m` | normalized `ConstraintLine` list and internal `(metric_line, tag)` tuples |
| `constraints_flat` | flattened `(flat_coords, tag)` pairs passed to the Rust mesher |
| `has_elevation` | whether source elevation/bathymetry is attached |
| `contour_level` | elevation contour used for the domain, or `None` for land-polygon domains |
| `raster_resolution_deg` | regional working raster grid spacing in degrees, or `None` for vector-only domains |
| `raster_windows` | metadata for local fine raster windows (`bbox`, `resolution`, `sources`, `simplify_tolerance`) |
| `to_metric(points_lonlat)`, `to_lonlat(points_m)` | coordinate conversion |
| `sample_elevation(points_m, fill=np.nan)` | bilinear bed-elevation sample |
| `elevation_grid(grid)` | resample elevation onto a `_core.SizeGrid` |
| `projection_scale_factor(points_m)` | local map scale `k = projected_length / geodesic_length` using `pyproj.Geod`; `1.0` for planar domains |
| `scale_factor_grid(grid)` | return a `_core.SizeGrid` of `k(x, y)` values on `grid` |
| `from_arrays(...)` | alias for `from_planar` |

## Raster ingestion (`oceanmesh_rs.rasters`)

Windowed multi-tile, directory, glob, list, and VRT reading is implemented in Python with `rasterio` (GDAL stays in the Python layer; `oceanmesh-core` stays pure Rust).

```python
from oceanmesh_rs.rasters import (
    RasterMosaic,
    blend_topobathy,
    contour_water_geometry,
    normalize_raster_sources,
    read_raster_mosaic,
    source_min_resolution_deg,
)
```

| Function | Description |
| --- | --- |
| `normalize_raster_sources(source)` | Accept a single file, `.vrt`, directory of `.tif`/`.tiff`/`.vrt`, glob, or list/tuple/set of them; returns sorted resolved paths. |
| `source_min_resolution_deg(source)` | Smallest pixel size (degrees) across source tiles. |
| `read_raster_mosaic(source, bbox, *, target_resolution=None, max_pixels=4_000_000, band=1, positive_down=False, scale=1.0, offset=0.0, resampling="average")` | Read a north-up lon/lat mosaic for `bbox` using per-tile `rasterio.windows.from_bounds` reads and `out_shape` decimation (GDAL overviews when present). Auto resolution is `max(sqrt(area / max_pixels), min_source_res)`. COG/GeoTIFF files with missing CRS are treated as EPSG:4326 when bounds look geographic; other CRSs are warped to EPSG:4326. Returns a `RasterMosaic`. |
| `RasterMosaic` | Dataclass with `values` (float64, NaN nodata, shape `(ny, nx)`), `bounds`, `transform`, `resolution`, `crs`, source basenames, and `decimation`. |
| `blend_topobathy(topo, bathy, *, blend_level=0.0, blend_half_width=2.0)` | Seam-safe merge on a shared grid: near-zero/negative topography uses valid negative bathymetry; positive/land-bleed bathymetry falls back to topographic water elevation; above `blend_level` a one-sided smoothstep blends toward topographic land heights; nodata falls back to the other source. |
| `contour_water_geometry(mosaic, contour_level, bbox, *, simplify_tolerance=0.0, min_area=0.0)` | Return a lon/lat water/inundation polygon (or multipolygon) where `values <= contour_level`, clipped to `bbox`, with optional simplification and small-polygon filtering. |

`rasterio` reads are bounded to the requested `bbox`; combined with `max_raster_pixels` (default 4 million) and the explicit `raster_resolution` argument in `GeoData.from_files`, multi-gigabyte DEM tile collections stay within a few hundred MB of RAM. See `examples/merak_anyer_demnas.py` and `tests/test_rasters.py`.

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
    refinements=None,           # RefinementZone or dict entries (polygons/polylines)
    nested=None,                # None = auto (refinements with h_target < h0), True/False
    nested_boxes=None,          # explicit boxes: bbox 4-tuple, dict {geometry, spacing, tag}, geometry
    nested_spacing=None,        # optional max spacing for auto-generated refinement patches
)
```

If no size component is selected (and no refinement zones are given), the grid is constant `h0`. Components are combined by elementwise minimum, sanitized, clamped into `[h0, max_el]` (or `[h0, max observed]` when `max_el` is `None`), optionally refined by `refinements`, clamped with the minimum refinement target (`min(h0, h_target)`), gradient-limited, optionally CFL-limited, and gradient-limited again. Wavelength sizing uses `max(-z, 1 m)` as its depth, including on dry land.

**Nested multi-resolution mode** (`v0.3.0`): when `grid_spacing` is omitted and at least one refinement has `h_target < h0`, `EdgeFx` automatically builds a coarse base grid plus one fine patch grid per refinement zone (or uses explicit `nested_boxes`). Each patch is covered by a halo large enough for a `grade`-limited transition, solved with its refinements, and coupled to the coarser field by a pinned gradient limiter (`_core.NestedSizeGrid.synchronize`) so patch boundaries join continuously and `|∇h| <= grade` holds globally. Explicit `grid_spacing=...` preserves the single-grid path. Sampling returns the finest patch containing the query point and always falls back to the base grid outside patches.

### `RefinementZone`

```python
RefinementZone(
    geometry,                   # Shapely geom, GeoJSON dict/str, or (n, 2) NumPy array
    h_target,                   # target edge length inside the zone / corridor (m)
    buffer=0.0,                 # smoothstep transition distance outside the feature (m)
    kind=None,                  # "polygon" | "polyline" for raw arrays; auto for Shapely/GeoJSON
    tag=None,                   # optional diagnostic metadata
    crs=None,                   # optional source CRS; WGS84 lon/lat auto-detected when omitted
)
```

- **Polygon zones:** every interior domain point receives `h_target`; outside the boundary, size blends back to the background grid over `buffer` metres using a smoothstep.
- **Polyline zones:** a corridor of half-width `0.5 * h_target` around the polyline receives `h_target`; beyond the corridor, size blends back to background over `buffer`.
- Multiple zones are combined by elementwise minimum without coarsening the background, then the final grid is gradient-limited so `|h_i − h_j| <= grade * d_ij` on every grid edge. `h_target` may be smaller than `h0`; use `grid_spacing` fine enough to resolve the zone. The combined field is available as component `"refine"`.
- Raw NumPy arrays require `kind="polygon"` or `kind="polyline"` unless they are closed rings (first point repeated, which are treated as polygons). Polygon geometries may include holes.
- `crs="EPSG:4326"` (or any `pyproj` CRS) reprojects WGS84 lon/lat arrays, Shapely geometries, or GeoJSON into the `GeoData` projected CRS; when `crs` is omitted, geographic-looking coordinates inside the domain bbox are auto-detected as WGS84 and reprojected.

| Member | Description |
| --- | --- |
| `grid` | active Rust sizing source (`_core.SizeGrid` or `_core.NestedSizeGrid`) |
| `is_nested`, `nested_grid`, `nested_patches` | nested-mode flag, `NestedSizeGrid` object, and patch metadata (`bbox`, `spacing`, `kind`, `tag`, `n_refinements`) |
| `x`, `y`, `values` | base background grid axes and `(ny, nx)` target size values (m, true/geodesic lengths) |
| `elevation` | `(ny, nx)` resampled bed elevation or `None` |
| `component_names`, `component(name)` | active component grids (`dis`, `wl`, `slp`, `fs`, `ch`, `refine`) |
| `refinements` | normalized `RefinementZone` list |
| `scale_factor(points)`, `scale_factor_values` | local map scale `k(x,y)` sampled at metric points or on the sizing grid (all `1` for planar domains) |
| `stats()` | `{"min", "max", "mean"}` in metres across base and all nested patches |
| `sample(points)`, `__call__(points)` | bilinear interpolation at `(N,2)` metric points using the finest containing patch |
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
    fv_optimize=False,          # run finite-volume optimization after generation
    fv_iterations=6,
    fv_min_angle_deg=20.0,
    fv_obtuse_angle_deg=120.0,
    fv_smoothing=0.25,
)
mesh = meshgen.generate(title=None, progress=None)   # alias: .run()
```

Generation stages:

1. Resample exterior/hole rings at local size spacing (using the local nested size-function lookup inside refinement patches); merge sub-grid boundary slivers, remove acute needles/self-approaches, drop sub-grid islands/gaps plus separate water components smaller than `0.25 * h^2`, and deterministically nudge coincident vertices shared by touching water polygons so CDT constraints stay exact. The filter domain is built from the exact simplified rings used as CDT constraints.
2. Resample `GeoData` internal hard-constraint polylines at local size spacing, validate that they lie strictly inside water and do not intersect, and append them as CDT constraint edges with tagged `ConstraintGroup` metadata. Constraint nodes are locked on their polylines; interior nodes are kept clear of constraints and the domain boundary.
3. Estimate the interior node count from water area and local sizing; place seedable adaptive Poisson-disk nodes (`SplitMix64`), and apply the local projection scale factor `k(x, y)` (`h_projected = h * k`) when the domain has a geographic projection.
4. Repeat constrained Delaunay triangulation (`spade`), centroid-in-domain filtering, and damped spring + Laplacian relaxation until convergence.
5. Cleanup (orientation, degenerate/duplicate removal, interior low-valence cavity repair, boundary ear/low-valence vertex removal for boundary slivers, short boundary-edge collapses, sliver edge flips, quality-guarded Laplacian smoothing, and targeted boundary-aware interior vertex angle optimization) with vertex-link manifoldness checks and constraint edges/vertices protected from flips, collapses, merges, and smoothing; assign labeled open/land nodestrings from open-boundary polylines, validate topology and constraint-edge presence, and interpolate source bathymetry onto nodes (wet-clamped for water-only domains). `generate(progress=callback)` calls `callback(event)` with `{"stage", "iteration", "max_iterations", "displacement", "nodes", "elements"}` at `resample`, `poisson`, each `relax` iteration, and `finalize`; exceptions raised by the callback propagate out of `generate()`.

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
| `nodestrings` | list of `Nodestring(tag, nodes, label=None)` with `tag` in `{"open", "land"}` and optional open-boundary labels |
| `open_nodestrings`, `land_nodestrings` | filtered nodestring lists |
| `constraint_groups` | list of `ConstraintGroup(tag, nodes, closed)` preserved internal breaklines |
| `constraint_edges` | `(k, 2)` uint32 undirected internal constraint edges |
| `boundary_edges` | `(k, 2)` undirected boundary edges |
| `boundary_loops()` | list of ordered boundary loops |
| `n_nodes`, `n_elements`, `title` | mesh metadata (`title` is settable) |
| `total_area()` | sum of triangle areas (m²) |
| `quality(dt=None)` | dict: area stats, min/median/max angles, min/median/mean quality, max aspect ratio, mean/max skewness, `obtuse_count`/`obtuse_fraction` (>90°), `severely_obtuse_count`/`severely_obtuse_fraction` (>120°), `fv_orthogonality_mean_deg`/`fv_orthogonality_max_deg` (centroid-to-face-normal deviation), `fv_circumcenter_offset_mean`/`fv_circumcenter_offset_max`, `rx0`/`rx0_max`/`rx0_mean`, `cfl_dt` (s), optional CFL min/max when `dt` is given |
| `validate()` | `ValidationReport(valid, errors, n_boundary_edges, n_boundary_loops, n_components)` |
| `orient_ccw()` | fix clockwise triangles in place |
| `cleanup(smoothing_iterations=8, fix_low_valence=True, flip_slivers=True)` | cleanup report dict |
| `smooth_bathymetry(max_rx0=0.2, max_iter=50, preserve_boundary=False)` | deterministic wet-node smoothing of `z` until `rx0 <= max_rx0`; returns `{"iterations", "initial_rx0", "final_rx0", "converged", "max_change_m"}` |
| `optimize_fv(*, max_iter=6, obtuse_angle_deg=120.0, min_angle_deg=20.0, smoothing=0.25, flip_obtuse=True, smooth_interior=True)` | deterministic finite-volume cleanup: flips interior non-constraint obtuse diagonals and smooths free interior nodes toward area-weighted centroid/circumcenter targets while locking boundary and PSLG constraint edges; returns before/after flips, moves, obtuse counts, min angles, orthogonality metrics |
| `clip(polygon, *, crs=None, validate=True)` | valid 2-manifold sub-mesh of elements whose centroids lie inside `polygon` (Shapely, GeoJSON, ring, or `(exterior, holes)`); reprojects when `crs` is given; preserves elevation, constraint tags, CRS, and open/land nodestring labels, rebuilding cut boundary as land |
| `sample_raster(source, *, band=1, scale=1.0, offset=0.0, positive_down=False, resampling="bilinear", target_resolution=None, max_pixels=4_000_000, fill="mean", crs=None)` | bilinear nodal sampling of a multi-tile/directory/glob/VRT raster using the windowed loader; nodes are converted to WGS84 using `crs` or `mesh.crs`; `fill` accepts a number, `"mean"`, `"median"`, or `None` (NaN) |
| `explore(output_html=None, *, title=None, max_elements=None)` | self-contained HTML diagnostic viewer coloring elements by `min_angle_deg`/`max_angle_deg`/`rx0`/`cfl_dt` with mesh-edge and constraint-edge overlays and hover metrics |
| `interpolate_bathymetry(edgefx_or_grid, fill=0.0)` | Rust-side interpolation from an elevation grid |
| `sample_bathymetry(geodata=None, fill=np.nan)` | sample source raster at mesh nodes; clamps wet-domain elevations to `<= 0.0` when `geodata.contour_level` is `None` or `<= 0.0` while preserving positive elevations for explicit wetting/drying (`contour_level > 0`) |
| `assign_nodestrings(open_boundaries=None, *, labels=None)` | re-tag boundary nodestrings (uses `GeoData.open_boundary_labels` when available) |
| `set_nodestrings(items)` | replace nodestrings from `Nodestring`, `(tag, nodes)`, or `(tag, nodes, label)` items |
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

### Bathymetry conditioning and stability diagnostics

`mesh.quality()` reports two solver-stability diagnostics in addition to geometric quality:

`obtuse_count` and `obtuse_fraction` count triangles whose maximum angle is strictly greater than 90°; `severely_obtuse_count` and `severely_obtuse_fraction` use strictly greater than 120°. Each fraction divides by the number of elements.

- `rx0` (same value as `rx0_max`): Beckmann–Haidvogel topographic slope factor over edges whose two nodes are wet (`z < 0`), `max |h_i − h_j| / (h_i + h_j)` with `h = -z`; `rx0_mean` is the edge mean.
- `cfl_dt`: minimum over triangles of `h_min / mean_node_speed`, where `h_min` is the shortest triangle edge and each node speed is `sqrt(g · H) + sqrt(g / H)` with `g = 9.807` and `H = max(-z, 1)` (metres/second). `quality(dt=...)` uses the same speed for its Courant numbers; `SizeGrid.limit_cfl` uses the same node-speed formula.

Heavy Rust sizing, meshing, smoothing, optimization, and mesh file I/O release the Python GIL. `MeshGen.generate(progress=...)` reacquires it for each Python callback; callback exceptions propagate to the caller.

`mesh.smooth_bathymetry(max_rx0=0.2, max_iter=50, preserve_boundary=False)` reduces steep continental-slope/nearshore bathymetry jumps deterministically without touching node coordinates, elements, or nodestrings:

- wet edges are projected pairwise in log-depth space (`|ln h_i − ln h_j| <= ln((1 + r)/(1 − r))`, `r = max_rx0`) in cyclic sweeps;
- dry nodes (`z >= 0`) are preserved; `preserve_boundary=True` pins boundary-node depths;
- only nodes whose `z` actually changed are written back, keeping fixed boundary values exact;
- returns `iterations`, `initial_rx0`, `final_rx0`, `converged`, and `max_change_m`.

### Projection scale-factor correction

`GeoData.projection_scale_factor(points_m)` computes the local conformal map scale `k = projected_length / geodesic_length` using `pyproj.Geod` finite differences on the inverse projection; planar domains without a geographic CRS return `1.0`. `EdgeFx` evaluates `k` on the sizing grid (`scale_factor_values`, `scale_factor(points)`), and `MeshGen` multiplies projected target sizes by `k` so that projected edge lengths `h * k` correspond to true geodesic edge lengths `h` at the projection center and outer corners of wide multi-degree domains. Planar domains are untouched (`k = 1`).

### Nested sizing, labeled boundaries, and FV optimization (v0.3.0)

- **Nested sizing:** `EdgeFx(..., nested=True)` or automatic nested mode creates one patch grid per `RefinementZone` (spacing = `h_target` or `nested_spacing`, halo covering `buffer + (local_background_max - h_target)/grade * 1.15 + 6 * spacing`) or explicit `nested_boxes` entries (`bbox` 4-tuple, or dict `{"geometry": ..., "spacing": ..., "tag": ...}`). Patches are synchronized coarse-to-fine with pinned perimeter values; perimeter nodes lying on the domain outer boundary are left unpinned so fine patches can transition to the edge. `EdgeFx.stats()`/`sample()` evaluate the composite nested field.
- **Finite-volume optimization:** `mesh.optimize_fv(...)` runs deterministic passes of (1) obtuse-angle diagonal flips on interior non-constraint edges that strictly reduce the local maximum angle while respecting a minimum-angle floor and positive signed areas, and (2) centroid/circumcenter-aware interior node smoothing that improves local angle quality without violating positive areas or decreasing the floor. Boundary vertices and all constraint-group vertices/edges are locked, so `validate()` stays valid and `constraint_groups`/`constraint_edges` are unchanged. The returned report includes `iterations`, `flips`, `smoothed_moves`, before/after `obtuse_*`, `min_angle_*_deg`, and orthogonality mean/max.
- **Sub-mesh clipping:** `mesh.clip(polygon, crs=...)` keeps triangles whose centroids lie inside the polygon, compacts used nodes and elevation, rebuilds boundary loops splitting open runs using the original open/land edge tags and labels (new cut edges become land), and keeps surviving contiguous constraint segments. The result is validated before return.
- **Raster sampling:** `mesh.sample_raster(...)` accepts the same sources as `GeoData.from_files` (`GeoTIFF`, directory, glob, list, `.vrt`), converts projected nodes to WGS84 through `mesh.crs` (or an explicit `crs` override), reads a windowed/decimated mosaic covering the mesh bbox, samples bilinearly at pixel centers, and applies the requested nodata fallback. Use it for Manning's `n`, bottom roughness, or land-cover attributes per node.
- **Diagnostics:** `mesh.explore(output_html=...)` returns/writes a standalone HTML page with embedded JSON arrays and canvas rendering; it needs no external JavaScript/CDN. Element color modes are `min_angle_deg`, `max_angle_deg`, `rx0`, and `cfl_dt`; constraint edges are overlaid in red with toggles for mesh edges/constraints and hover readouts.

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

- `fort.14`: ADCIRC open/land boundary sections, grouped open-first then land; nodes numbered 1-based; depth = `-z`; mainland `IBTYPE = 0`, islands `IBTYPE = 1`. Labeled nodestrings append an ADCIRC-safe `[nodestring i label: ...]` marker to the header line.
- `.gr3`: SCHISM hgrid triangle lines `id 3 n1 n2 n3` and open/land boundary sections; depth = `-z`.
- `.2dm`: `MESH2D`, `E3T`, `ND`, and `NS n1 n2 ... -last id` lines; ID 1 marks land and 2 marks open boundaries; elevation stored directly.
- `.msh`: Gmsh 2.2 ASCII; triangles in physical group `ocean`, boundary lines tagged `land_boundary` (physical 1) / `open_boundary` (physical 2); the reader follows all boundary branches at multi-way junctions. Node/element records are compatible with WAVEWATCH III `READMSH`. Labeled nodestrings are preserved in a Gmsh `$Comments` block of `nodestring <i> label: ... nodes: ...` lines.
- `ww3obc`: comment header plus lines `element_index n_tags tag node_id` (`tag = 2`, 1-based node ids) for WAVEWATCH III `READMSHOBC`.
- `fvcom`: `Node Number = N` / `Cell Number = M` headers, 1-based cells followed by nodes (`id x y depth`) in `_grd.dat`, `_dep.dat` with `X Y depth`, `_obc.dat` with `OBC Node Number = K` and lines `index node_id 1`.
- `mike21`: DHI ASCII header `100079 1000 n_nodes projection`, nodes `id x y z code`, element header `n_elements 3 21`, and triangles `id n1 n2 n3`; node codes are 0 interior, 1 land, 2+ open. String boundary labels are not stored. Geographic CRS uses `LONG/LAT`, Northern WGS84 UTM uses `UTM-{zone}`, and other projected CRS uses a single-line ESRI WKT1 `PROJCS[...]` header.
- `triangle`: `.node` header `N 2 1 1` with `id x y attr marker` (marker 1 open, 2 land, 0 interior); `.ele` header `M 3 0` with `id n1 n2 n3`.
- SWAN boundary export: comment header plus one row `x1 y1 x2 y2 n_nodes` per open nodestring.
- UGRID 1.0: `mesh2d` topology variable with `cf_role="mesh_topology"`, `topology_dimension=2`, node/face/edge coordinates, 0-based `mesh2d_face_nodes`/`mesh2d_edge_nodes`/`mesh2d_face_edges` connectivities, CRS variable (`grid_mapping="crs"`), and `mesh2d_depth` / `mesh2d_bed_elevation` / `mesh2d_bathymetry` node variables under `Conventions = "CF-1.8 UGRID-1.0"`. Boundary nodestrings are also written as `mesh2d_nodestring_nodes` (0-based, -1 padded), `mesh2d_nodestring_type` (0 land / 1 open), and, when labeled, `mesh2d_nodestring_label` (UTF-8 character variable) referenced from the topology attributes.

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
nested = true                    # optional; default auto when a refinement h_target < h0
fv_optimize = false              # optional finite-volume orthogonality pass
fv_iterations = 6                # optional FV iterations (default 6)
formats = ["fort14", "gr3", "2dm", "msh", "swan"]  # also: mesh, triangle, fvcom, ww3obc; default ["fort14", "gr3"]

# Bathymetry: either a constant elevation or a north-up 2-D elevation grid.
constant_elevation = -50.0
# elevation = [[-10.0, -11.0], [-12.0, -13.0]]   # row 0 = north
# elevation_bounds = [west, south, east, north]  # defaults to domain bbox

# Unlabeled legacy form or named (labeled) form:
open_boundaries = [
  [ [0.0, 0.0], [12000.0, 0.0] ],
  { points = [ [12000.0, 0.0], [12000.0, 12000.0] ], label = "east_open" }
]

# Optional localized refinement zones (polygons and/or polylines).
[[refinements]]
h_target = 220.0
buffer = 400.0
polylines = [ [ [3000.0, 1000.0], [3000.0, 7000.0] ] ]
polygons = []

[[refinements]]
h_target = 180.0
buffer = 300.0
polygons = [ { exterior = [ [6000.0, 3000.0], [8000.0, 3000.0], [8000.0, 5000.0], [6000.0, 5000.0] ], holes = [] } ]

# Optional internal hard-constraint breaklines with group tags.
[[constraints]]
tag = "breakwater"
points = [ [1500.0, 6500.0], [4500.0, 6500.0] ]

[[polygons]]
exterior = [ [0.0, 0.0], [12000.0, 0.0], [12000.0, 12000.0], [0.0, 12000.0] ]
holes = [ [ [4000.0, 4000.0], [8000.0, 4000.0], [8000.0, 8000.0], [4000.0, 8000.0] ] ]
```

Each `[[refinements]]` entry accepts `h_target`, optional `buffer`, and `polygons`/`polylines` geometry; each `[[constraints]]` entry accepts `points` and an optional `tag`. With `nested = true` (or automatically when a refinement `h_target < h0`), the CLI builds a coarse regional grid plus one nested patch per refinement with a gradient-limited halo, mirroring Python `EdgeFx`. `open_boundaries` entries may be raw point lists or tables with `points` and an optional `label`; CLI outputs preserve labels in `fort.14`, `.gr3`, and Gmsh `.msh`. `Mesh.write_ugrid()` also preserves labels in CF/UGRID 1.0 NetCDF. MIKE 21 `.mesh` stores numeric boundary codes (1 land, 2+ open) without string labels. `fv_optimize = true` runs `optimize_fv` after meshing (before/after optional elevation interpolation) while protecting boundary and constraint edges. Outputs are written to `<out-dir>/<name>.fort.14`, `<name>.gr3`, `<name>.2dm`, `<name>.msh`, `<name>_open.swan`, `<name>.mesh`, `<name>.node`+`<name>.ele`, `<name>_grd.dat`+`<name>_dep.dat`+`<name>_obc.dat`, and `<name>.obc`. Generated meshes are validated before writing; the command prints node/element counts, nested status, min/median angles, mean quality, >90° obtuse and >120° severely obtuse counts, `rx0`, and `cfl_dt`.

## Verification and benchmarks

- `tests/test_third_party_readers.py` validates exports with independent readers rather than only self-round-trips:
  - CF/UGRID 1.0 `.nc` is parsed and topology-checked by `xugrid` (node/face/edge counts, connectivities, face areas, exterior boundary edges, CRS, depth/bathymetry signs) and by `uxarray` when installed.
  - Gmsh 2.2 `.msh` is read by `meshio` (points + bed elevation, triangle/line blocks, physical group ids and per-line boundary tags).
  - MIKE 21 `.mesh` is opened by `mikeio.Mesh` and checked against independent node, element, and boundary-code assertions.
  - SMS `.2dm` is validated by a standalone strict parser in the test suite (`meshio` 5.3.5 does not implement an SMS 2DM reader): counts, 1-based indices, 2-manifold edges, authoritative bed elevation, and signed open-boundary nodestrings.
  - ADCIRC `fort.14` (including mainland `IBTYPE = 0` and island `IBTYPE = 1`), SCHISM `.gr3`, FVCOM (`_grd.dat`/`_dep.dat`/`_obc.dat`), Triangle `.node`/`.ele`, WW3 `.obc`, and SWAN boundary exports are checked against independent header/index/sign/boundary-tag assertions.
- `tests/test_v02_features.py` covers localized polygon/polyline refinement zones (target lengths and global gradient limits), tagged hard-constraint preservation and cleanup protection, and wide-domain true geodesic edge-length accuracy under projection scale-factor correction; Rust unit/`proptest` tests cover the same invariants.
- `tests/test_v03_features.py` plus Rust unit/`proptest` and CLI integration tests cover nested patch gradient limits/determinism, auto-CRS refinement/constraint inputs, named open-boundary label round-trips across `fort.14`/`.gr3`/Gmsh `.msh`/UGRID, MIKE 21 numeric boundary codes, multi-tile `sample_raster` nodata fallbacks, FV quality diagnostics and constraint-safe `optimize_fv`, planar/geographic `clip`, self-contained `explore` HTML, and progress callbacks.
- `tests/test_topobathy_fixes.py` covers DEMNAS sea-fill + coarse positive bathymetry blending, narrow island–mainland channel isolation, wet-node `z <= 0` clamping for `contour_level=0` vs positive preservation for `contour_level>0`, hybrid vector-coastline + topobathy domains, local fine `raster_windows`, and nested `EdgeFx` boundary resampling preserving locally resolved islands/channels when global `h0` is much coarser.
- Benchmark runners and recorded results live in [`benchmarks/`](../benchmarks/):
  - `benchmarks/run_benchmarks.py` — Sunda Strait / Banten at coarse/medium/high resolution (wall time, throughput, peak RSS, quality).
  - `benchmarks/run_topobathy_benchmark.py` — Merak–Anyer high-resolution DEMNAS + BATNAS topobathy preset and the nested `merak_port` preset (both with 0.0001° local raster windows; 35 m/140 m patches, named boundaries, breakwater constraint, FV optimization, smoothing, `rx0`, `CFL dt`).
  - `benchmarks/results/benchmarks.{json,md}`, `topobathy_benchmarks.{json,md}`, `benchmark_plot.png`, and `comparison.md` (isolated `CHLNDDEV/oceanmesh` install attempt and environment friction).

## License

MIT - see [`LICENSE`](../LICENSE).
