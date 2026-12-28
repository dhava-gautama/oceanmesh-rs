# Changelog

All notable changes to `oceanmesh-rs` are documented in this file.

## [0.3.0] - 2026-12-27

### Added

- Multi-resolution nested sizing in `EdgeFx` (`nested=True`, `nested_boxes`,
  `nested_spacing`): coarse regional background grids are coupled to fine local
  patches generated around `RefinementZone`s or explicit boxes and synchronized
  with a pinned gradient limiter so `|∇h| <= grade` holds across patch
  boundaries. Low-memory telescoping meshes (e.g. a 35 m port basin inside a
  300 km regional domain) stay well under 1 GB RSS; the single-grid path is
  unchanged when `grid_spacing` is explicit or no nested patch is needed.
- Automatic CRS reprojection for `RefinementZone` and `ConstraintLine` /
  constraint GeoJSON inputs (WGS84 lon/lat arrays, Shapely geometries, or
  GeoJSON strings with optional `crs="EPSG:4326"`).
- Named open-boundary segments (`OpenBoundary`, dicts, or `(geometry, label)`
  tuples) stored on `GeoData` and preserved as `Nodestring.label` across
  `fort.14`, `.gr3`, Gmsh `.msh`, and CF/UGRID 1.0 NetCDF exports
  (UGRID writes `mesh2d_nodestring_nodes`, `mesh2d_nodestring_type`, and
  `mesh2d_nodestring_label`). MIKE 21 `.mesh` stores numeric boundary codes
  (1 land, 2+ open) without string labels.
- Nodal raster sampling through `Mesh.sample_raster(...)`, reusing the windowed
  multi-tile/VRT loader with bilinear sampling and numeric/mean/median/None
  nodata fallbacks.
- Finite-volume diagnostics in `Mesh.quality()`: `max_angle_deg` (already
  present) plus `obtuse_count`/`obtuse_fraction` for triangles above 90°,
  `severely_obtuse_count`/`severely_obtuse_fraction` above 120°, `fv_orthogonality_*_deg`
  (cell-centroid to face-normal deviation), and `fv_circumcenter_offset_*`.
- Deterministic, constraint-safe `Mesh.optimize_fv(...)` (and
  `MeshGen(fv_optimize=True)`) with obtuse-angle edge flips and
  centroid/circumcenter-aware interior smoothing while locking boundary and
  PSLG constraint edges; `oceanmesh-cli generate` exposes `fv_optimize` and
  `fv_iterations`.
- `Mesh.clip(polygon, crs=...)` for valid 2-manifold sub-mesh extraction with
  rebuilt open/land nodestrings, preserved elevation, constraint tags, and CRS.
- Self-contained HTML diagnostics through `Mesh.explore(output_html=...)`
  coloring elements by `min_angle_deg`, `max_angle_deg`, `rx0`, or `cfl_dt`
  with constraint-edge overlays.
- Optional progress callback on `MeshGen.generate(progress=...)` emitting
  `resample`, `poisson`, `relax`, and `finalize` events.
- Heavy Rust sizing, mesh generation, smoothing, optimization, and mesh file I/O
  release the Python GIL; progress callbacks reacquire it for each invocation.
- CLI `generate` support for `nested`, named open boundaries
  (`open_boundaries = [{ points = [...], label = "..." }]`), and
  `fv_optimize`/`fv_iterations`.
- `examples/merak_port_showcase.py` with a four-panel telescoping visual
  (`docs/images/merak_port_nested_mesh.png`) combining a regional Sunda Strait
  forcing box, 35 m Merak Port/Pulau Merak Besar refinement, 140 m
  Merak–Bakauheni ferry corridor, tagged breakwater constraint, named open
  boundaries, FV optimization, and `rx0` smoothing; benchmark preset
  `merak_port` added to `benchmarks/run_topobathy_benchmark.py`.

- Topobathy blending now protects valid negative offshore bathymetry from DEMNAS sea-fill (`0.0`/near-zero) and prevents coarse positive bathy land-bleed from fusing narrow islands/channels; wet-domain mesh nodes are clamped to `z <= 0.0` when `contour_level <= 0` or for vector water domains, while explicit wetting/drying domains (`contour_level > 0`) retain positive overland elevations.
- `GeoData.from_files(..., raster_windows=...)` supports local finer working windows (e.g. `0.0001°` / ~11 m around a port/channel) on top of the regional raster mosaic within `max_raster_pixels`, including per-window `simplify_tolerance` and source overrides; hybrid `land_path` + topobathy domains work without shoreline land spikes.
- Deterministic cleanup now removes boundary slivers via boundary ear/low-valence removal, short boundary-edge collapses, and boundary-aware interior vertex optimization with vertex-link manifold checks; touching water-polygon boundary vertices are de-duplicated during resampling, recovering `min_angle >= 20°` on the Merak Port transition while keeping breakwater constraints locked.

### Changed

- The pinned grid gradient limiter lowers sizes monotonically while preserving
  pinned cells; sizing re-limits gradients after applying CFL bounds.
  Wavelength sizing uses a 1 m minimum depth on dry land, and mesh CFL
  diagnostics use the same gravity-wave speed convention as CFL sizing.
- The Gmsh reader traverses all boundary branches at multi-way junctions.
  Exports follow SCHISM `.gr3`, MIKE 21 `.mesh`, FVCOM `*_grd.dat`, SMS `.2dm`,
  and ADCIRC `fort.14` formats, including ADCIRC mainland `IBTYPE = 0` and
  island `IBTYPE = 1`. Tests open MIKE 21 output with `mikeio` and apply strict
  independent format checks to the other solver files.

- Sub-grid water components (tiny contour ponds/islets) are dropped during
  boundary resampling, and CDT construction uses spade's non-panicking
  `try_bulk_load_cdt` conflict path, improving robustness on complex coastal
  contours.
- `Mesh.nodestrings` now carries optional labels; `Nodestring` gains `label`,
  `Mesh.assign_nodestrings(..., labels=...)` accepts labels, and
  `Mesh.set_nodestrings` accepts `(tag, nodes, label)` triples.
- CLI constant-size size-grid fallback now uses `h0` to match Python `EdgeFx`
  semantics.

## [0.2.0] - 2026-12-27

### Added

- Localized refinement zones: `RefinementZone` and `EdgeFx(refinements=...)`
  accept refinement polygons and polylines (NumPy arrays, Shapely geometries,
  or GeoJSON) with per-zone `h_target` and optional transition `buffer`,
  evaluated with `rstar` spatial indexes and blended through the gradient
  limiter (`|∇h| <= grade`). Supported in `oceanmesh-cli generate` via
  `[[refinements]]` config entries.
- Hard constraint polyline (PSLG breakline) support in `GeoData` and `MeshGen`:
  breakwaters, seawalls, jetties, and channels are resampled at local sizing,
  inserted as `spade` CDT constraint edges, locked during relaxation, protected
  from sliver flips/collapses during cleanup, and exposed as tagged
  `Mesh.constraint_groups` / `Mesh.constraint_edges`. Supported in the CLI via
  `[[constraints]]` config entries.
- Projection scale-factor correction (`GeoData.projection_scale_factor`,
  `GeoData.scale_factor_grid`, `EdgeFx.scale_factor`) applied by `MeshGen` so
  projected target lengths `h * k(x, y)` produce true geodesic edge lengths
  across wide multi-degree domains while planar domains remain at `k = 1`.
- Runnable `examples/refinement_constraints_showcase.py` with a committed
  diagnostic visual (`docs/images/refinement_constraints_scale_showcase.png`)
  covering port/channel refinement, a tagged breakwater constraint, and a
  wide-domain geodesic edge-length scale check.

## [0.1.1] - 2026-12-27

### Changed

- Python wheels now use the PyO3 `abi3-py310` stable ABI: one wheel per
  OS/architecture covers Python 3.10 through 3.14+ on Linux (manylinux
  x86_64/aarch64), macOS (x86_64/arm64), and Windows x64.
- Upgraded to `pyo3` 0.30.1 and `rust-numpy` 0.30 for Python 3.14 support;
  fixed single-point CRS transforms for older `pyproj`/NumPy combinations.
- PyPI releases now use Trusted Publishing (OIDC) with PEP 740 attestations.
  The release workflow smoke-tests wheels on Python 3.10 and 3.14 and publishes
  from the isolated `pypi` environment.
- Refreshed README packaging details, benchmark table, and Python 3.10–3.14
  version metadata.

### Added

- Zero-setup Google Colab quickstart notebook
  (`examples/colab_quickstart.ipynb`) that builds, diagnoses, plots, and exports
  a Sunda Strait / Banten fixture mesh.

## [0.1.0] - 2026-12-27

Initial public release.

### Added

- Pure-Rust `oceanmesh-core` geometry, sizing, constrained DistMesh-style mesh
  generation, topology cleanup, validation, bathymetry interpolation, and
  diagnostics (`rx0`, `cfl_dt`).
- Exact-predicate geometry primitives (`robust`) with spatial indexing (`rstar`)
  and `rayon` parallelism: point-in-polygon (`inpoly`), signed distance
  (`dpoly`), and gradient limiting (`limgrad`).
- Coastal size functions in `EdgeFx`: shoreline distance, M2 wavelength/CFL
  bathymetry-aware sizing, topographic slope, channel/feature sizing, and
  nested/blended size functions.
- Deterministic, crossing-safe boundary resampling and boundary-aware sliver
  cleanup producing valid 2-manifold meshes with positive counter-clockwise
  triangles (minimum angle ≥ 20° on Sunda Strait/Banten presets).
- Solver-ready native I/O: ADCIRC `fort.14`, SCHISM `.gr3`, SMS/TUFLOW FV
  `.2dm`, Gmsh 2.2 `.msh` (WAVEWATCH III/Thetis/Firedrake), SWAN boundaries and
  Triangle `.node`/`.ele`, FVCOM bundles, MIKE 21 `.mesh`, WW3 `.obc`, and
  CF/UGRID 1.0 NetCDF (`write_ugrid` in Python).
- Python API (`oceanmesh_rs`) with zero-copy NumPy arrays, CRS reprojection
  (`to_lonlat`, `reproject`), bathymetry sign conventions, deterministic
  `smooth_bathymetry`, plotting, and xarray/GeoJSON/GeoPackage export helpers.
- Windowed multi-tile/directory/glob/VRT raster ingestion and smoothstep
  topobathy blending with contour-based domain extraction validated on DEMNAS
  and BATNAS tiles.
- Standalone `oceanmesh` CLI with `generate`, `info`, `validate`, and `convert`.
- Showcase examples for Sunda Strait, Banten, and Merak–Anyer (DEMNAS + BATNAS),
  reproducible public-data helper, and Sunda Strait/Banten/DEMNAS benchmarks.
- Rust unit/property tests, Python tests (including `hypothesis`, third-party
  reader validation via `xugrid`, `uxarray`, `meshio`, `mikeio`, and strict format
  parsers), and cross-platform wheel CI.

[0.3.0]: https://github.com/dhava-gautama/oceanmesh-rs/releases/tag/v0.3.0
[0.2.0]: https://github.com/dhava-gautama/oceanmesh-rs/releases/tag/v0.2.0
[0.1.1]: https://github.com/dhava-gautama/oceanmesh-rs/releases/tag/v0.1.1
[0.1.0]: https://github.com/dhava-gautama/oceanmesh-rs/releases/tag/v0.1.0
