# Changelog

All notable changes to `oceanmesh-rs` are documented in this file.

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
  reader validation via `xugrid`, `uxarray`, `meshio`, and strict format
  parsers), and cross-platform wheel CI.

[0.2.0]: https://github.com/dhava-gautama/oceanmesh-rs/releases/tag/v0.2.0
[0.1.1]: https://github.com/dhava-gautama/oceanmesh-rs/releases/tag/v0.1.1
[0.1.0]: https://github.com/dhava-gautama/oceanmesh-rs/releases/tag/v0.1.0
