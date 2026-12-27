# oceanmesh-rs

[![CI](https://github.com/dhava-gautama/oceanmesh-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/dhava-gautama/oceanmesh-rs/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/oceanmesh-rs.svg)](https://pypi.org/project/oceanmesh-rs/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/dhava-gautama/oceanmesh-rs/blob/main/LICENSE)
[![Rust MSRV: 1.85](https://img.shields.io/badge/rust-1.85%2B-orange.svg)](https://github.com/dhava-gautama/oceanmesh-rs/blob/main/rust-toolchain.toml)
[![Python: 3.10–3.14](https://img.shields.io/badge/python-3.10%E2%80%933.14-blue.svg)](https://github.com/dhava-gautama/oceanmesh-rs/blob/main/pyproject.toml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dhava-gautama/oceanmesh-rs/blob/main/examples/colab_quickstart.ipynb)

Fast, pure-Rust unstructured coastal ocean mesh generation with ergonomic Python bindings (`PyO3` + NumPy) and a standalone CLI.

`oceanmesh-rs` implements the four-stage OceanMesh2D workflow — **GeoData → EdgeFx → MeshGen → Mesh** — without CGAL, C++, GDAL, or MATLAB runtime dependencies. The Rust core handles exact-predicate geometry, spatial indexing, coastal size functions, constrained DistMesh-style mesh generation, topology cleanup, quality diagnostics, and native ocean-model I/O. Python handles geospatial files with standard wheel packages (`rasterio`, `pyogrio`/`shapely`, `pyproj`) and offers plotting and export helpers.

![Sunda Strait multi-island mesh](https://raw.githubusercontent.com/dhava-gautama/oceanmesh-rs/main/docs/images/sunda_strait_mesh.png)

*Sunda Strait (Selat Sunda) multi-island mesh (example preset) from full GEBCO_2020 + GSHHG data — 10,765 nodes, 19,525 elements, minimum angle 21.86°, median minimum angle 49.59°.*

```text
GeoData ──► EdgeFx ──► MeshGen ──► Mesh
 domain      sizing     constrained   cleanup, quality,
 + bathy     functions  DistMesh      validation, I/O
```

## Why oceanmesh-rs?

| | **oceanmesh-rs** | OceanMesh2D (MATLAB) | CHLNDDEV/oceanmesh (Python/C++) |
| --- | --- | --- | --- |
| Runtime | Pure Rust core, PyO3/NumPy Python layer, standalone CLI | MATLAB + `m_map` | Python bindings around CGAL/C++ |
| Install friction | Live on PyPI: `pip install oceanmesh-rs` prebuilt wheels for Linux/macOS/Windows (zero C++/CGAL); source install needs Rust 1.85+ | MATLAB license + manual setup scripts | CGAL, Boost/GMP/MPFR, C++ toolchain (or conda) |
| License | MIT | GPL-3.0 | GPL-3.0 |
| Native I/O | ADCIRC `fort.14`, SCHISM `.gr3`, CF/UGRID 1.0 `.nc`, FVCOM `.dat`, MIKE 21 `.mesh`, WW3 `.msh`/`.obc`, SWAN `.fort.14`/`.node`+`.ele`/boundary, SMS/TUFLOW FV `.2dm`, Gmsh `.msh` | ADCIRC, SCHISM, SMS, WW3 utilities | ADCIRC/SCHISM/SMS workflows |
| Determinism | Fixed-seed byte-deterministic output; lossless `fort.14`/`.gr3`/`.2dm` round-trips | MATLAB RNG and version dependent | Depends on CGAL/version/platform |
| Python API | `oceanmesh_rs`: `GeoData → EdgeFx → MeshGen → Mesh` | MATLAB classes/scripts | Python `oceanmesh` package |

## Supported ocean and wave models

`oceanmesh-rs` generates unstructured triangular meshes and exports solver-ready formats:

| Model / framework | Format | Notes |
| --- | --- | --- |
| ADCIRC | `fort.14` | Legacy open/land boundary sections; depth positive down; lossless round-trip |
| SCHISM | `.gr3` | Nodestring boundary section with signed open-boundary first node; depth positive down |
| Delft3D-FM / QGIS (MDAL) / uxarray | CF/UGRID 1.0 `.nc` | Node/face/edge coordinates and connectivity, CRS metadata, depth + elevation |
| FVCOM | `*_grd.dat`, `*_dep.dat`, `*_obc.dat` | 1-based grid, `X Y depth` depth file, open-boundary node list |
| MIKE 21 | `.mesh` | `[MESH]`/`[NODES]`/`[ELEMENTS]`/`[BOUNDARIES]`; type 1 land, type 2 open |
| WAVEWATCH III | `.msh` (+ `.obc`) | Gmsh 2.2 physical tags for open/land boundaries + `UGOBCFILE` open-boundary nodes |
| SWAN | `.fort.14`, `.node`+`.ele`, open-boundary `.swan` | Triangle `.node`/`.ele` with depth attribute and boundary markers |
| SMS / TUFLOW FV | `.2dm` | `MESH2D` with `E3T`, `ND`, and `NS` records; lossless round-trip |
| Thetis / Firedrake | `.msh` | Gmsh 2.2 ASCII with physical boundary groups |

`oceanmesh-rs` builds unstructured triangular meshes. Structured-grid frameworks such as MOM6/CROCODILE or CROCO/ROMS use separate curvilinear grid generators.

```python
from oceanmesh_rs import GeoData, EdgeFx, MeshGen

geodata = GeoData.from_files(
    (105.05, -6.95, 106.65, -5.70),
    "data/processed/sunda_land.geojson",
    "data/processed/sunda_bathy.tif",
)
edgefx = EdgeFx(geodata, h0=800.0, max_el=3200.0, dis=0.12, wl=60.0, grade=0.2)
mesh = MeshGen(geodata, edgefx, max_iter=14, seed=42).generate()

ll = mesh.to_lonlat()                       # WGS84 lon/lat copy; mesh.reproject(crs) also available
ll.write_fort14("sunda.fort.14")            # ADCIRC (depth positive down)
ll.write_ugrid("sunda_ugrid.nc")            # CF/UGRID 1.0 for Delft3D-FM, QGIS/MDAL, uxarray
ll.write_fvcom("sunda_fvcom")               # sunda_fvcom_grd.dat, _dep.dat, _obc.dat
ll.write_mike21("sunda.mesh")               # MIKE 21 ASCII; positive_down=False default
mesh.write_triangle("sunda_swan")           # metric mesh coords; use ll.write_triangle(...) for lon/lat
mesh.write_ww3_obc("sunda.obc")             # WAVEWATCH III open-boundary node ids (coordinate-independent)
```

`mesh.depth` returns bathymetry positive down (`-z`); `mesh.elevation` returns bed elevation positive up (`z`). `mesh.set_depth(values, positive_down=True)` accepts either convention. Exporter-specific conventions are documented in [`docs/API.md`](https://github.com/dhava-gautama/oceanmesh-rs/blob/main/docs/API.md).

## Installation

Install from PyPI (prebuilt abi3 wheels for Linux manylinux x86_64/aarch64, macOS x86_64/arm64, and Windows x64; Python 3.10–3.14+):

```bash
pip install oceanmesh-rs

# with geospatial, NetCDF/UGRID, and plotting extras:
pip install "oceanmesh-rs[geo,plot]"
```

Source install from GitHub (requires Rust 1.85+ and Python 3.10–3.14+):

```bash
pip install "git+https://github.com/dhava-gautama/oceanmesh-rs.git"

# with geospatial, NetCDF/UGRID, and plotting extras:
pip install "oceanmesh-rs[geo,plot] @ git+https://github.com/dhava-gautama/oceanmesh-rs.git"
```

Or clone and build locally:

```bash
git clone https://github.com/dhava-gautama/oceanmesh-rs.git
cd oceanmesh-rs
python3 -m venv .venv && source .venv/bin/activate
pip install -U pip maturin
maturin develop --release
# optional dev + geospatial extras:
pip install -e ".[dev]"
```

## Quickstart

```python
import numpy as np
from oceanmesh_rs import GeoData, EdgeFx, MeshGen

# Planar metric domain: a square with a square island hole (metres).
outer = np.array([[0, 0], [12000, 0], [12000, 12000], [0, 12000]], float)
island = np.array([[4000, 4000], [8000, 4000], [8000, 8000], [4000, 8000]], float)
open_boundary = [np.array([[0, 0], [12000, 0]])]

geodata = GeoData.from_planar(
    [(outer, [island])],
    open_boundaries=open_boundary,
    elevation=np.full((25, 25), -50.0),          # north-up bed elevation (m, +up)
    elevation_bounds=(0, 0, 12000, 12000),
)

edgefx = EdgeFx(
    geodata,
    h0=600.0,          # minimum edge length (m)
    max_el=2500.0,     # maximum edge length (m)
    dis=0.08,          # shoreline-distance growth rate
    wl=60.0,           # elements per M2 wavelength (needs bathymetry)
    grade=0.20,        # maximum size-function gradient
)

mesh = MeshGen(geodata, edgefx, max_iter=12, seed=7).generate()
print(mesh, mesh.quality())
print(mesh.validate())

mesh.write_fort14("annulus.fort.14")
mesh.write_gr3("annulus.gr3")
mesh.write_2dm("annulus.2dm")
mesh.write_msh("annulus.msh")
mesh.write_swan_boundary("annulus_open.swan")
```

### Multi-tile topobathy and contour domains (DEMNAS + BATNAS)

`GeoData.from_files` accepts a single raster, a tile directory, a glob, a list of tiles, or a `.vrt` for both `topo_path` (high-resolution topography/topobathy, e.g. DEMNAS) and `bathy_path` (offshore bathymetry, e.g. BATNAS, GEBCO, or SRTM15+). Tiles are read through `rasterio` windows (`from_bounds`) with `out_shape` overview decimation, and the working grid is capped by `max_raster_pixels` (default 4 million), so multi-gigabyte DEMs are never materialized at native resolution. Elevations are blended across a smoothstep seam (`blend_level ± blend_half_width`), and `contour_level` extracts the water/inundation domain (`0.0` m for a port/breakwater shoreline, `+10.0` m for overland wetting/drying). Land-polygon domains (`land_path=...`) and explicit CRS/projection options remain available as before.

```python
from oceanmesh_rs import GeoData, EdgeFx, MeshGen

geodata = GeoData.from_files(
    (105.74, -6.14, 106.04, -5.86),        # Merak–Anyer, northern Sunda Strait
    topo_path="data/demnas",               # GeoTIFF / tile directory / glob / list / .vrt
    bathy_path="data/batnas.tif",          # offshore bathymetry (m, +up)
    contour_level=0.0,                     # water where blended elevation <= 0 m
    raster_resolution=0.00035,             # ~40 m working grid (windowed reads)
    blend_level=0.0, blend_half_width=2.0, # smooth DEMNAS / BATNAS seam
)
edgefx = EdgeFx(geodata, h0=60.0, max_el=3000.0, wl=60.0, dis=0.17, grade=0.2)
mesh = MeshGen(geodata, edgefx, max_iter=16, seed=42).generate()

mesh.smooth_bathymetry(max_rx0=0.25, max_iter=400)  # deterministic, boundary-safe rx0 limiter
q = mesh.quality()
print(q["min_angle_deg"], q["rx0"], q["cfl_dt"])    # min angle, Beckmann–Haidvogel rx0, CFL dt (s)

ll = mesh.to_lonlat()
ll.write_fort14("merak_anyer.fort.14")
ll.write_ugrid("merak_anyer_ugrid.nc")
```

`mesh.quality()` reports the Beckmann–Haidvogel topographic slope factor `rx0` (maximum and mean of `|h_i − h_j| / (h_i + h_j)` over wet edges), `cfl_dt = min(edge_length) / sqrt(g · H_max)`, and the usual angle/area/skewness statistics. `mesh.smooth_bathymetry(max_rx0=..., max_iter=..., preserve_boundary=False)` adjusts only wet-node `z` values using deterministic log-depth cyclic projections (dry nodes and mesh geometry are untouched) until `rx0 <= max_rx0`, returning `initial_rx0`, `final_rx0`, `iterations`, `converged`, and `max_change_m`.

![Merak–Anyer DEMNAS/BATNAS topobathy mesh](https://raw.githubusercontent.com/dhava-gautama/oceanmesh-rs/main/docs/images/merak_anyer_demnas_mesh.png)

*Merak–Anyer (northern Sunda Strait) DEMNAS + BATNAS topobathy mesh — 16,870 nodes, 31,053 elements, minimum angle 23.69°, median minimum angle 49.45°, `rx0 = 0.25` after deterministic smoothing, `CFL dt = 1.13 s`; full domain (a) and nearshore zoom (b).*

### Localized refinement zones, hard constraints, and projection scaling (v0.2.0)

`EdgeFx` accepts localized refinement polygons and polylines through `RefinementZone` (NumPy arrays, Shapely geometries, or GeoJSON) with a local target edge length `h_target` and an optional transition `buffer`. Features are evaluated with `rstar` spatial indexes and blended through the gradient limiter, so `|∇h| <= grade` holds globally. Polylines refine a corridor of half-width `0.5 * h_target` around the line before transitioning back to the background over `buffer`. `GeoData` accepts internal hard-constraint polylines (breakwaters, seawalls, jetties, channels) with optional tags; `MeshGen` resamples them at the local size, inserts them into the constrained Delaunay triangulation, locks their nodes, and protects their edges during cleanup. `mesh.constraint_groups` and `mesh.constraint_edges` expose the preserved tagged constraints.

For geographic/projected domains, `GeoData.projection_scale_factor` and `EdgeFx.scale_factor` report the local map scale `k = projected_length / geodesic_length`; `MeshGen` applies `h * k` in projected space so generated edge lengths match true geodesic target lengths at both the projection center and outer corners of wide domains. Planar domains keep `k = 1`.

```python
import numpy as np
from oceanmesh_rs import EdgeFx, GeoData, MeshGen, RefinementZone

outer = np.array([[0, 0], [12000, 0], [12000, 10000], [0, 10000]], float)
port = np.array([[3000, 3000], [7000, 3000], [7000, 7000], [3000, 7000]], float)
breakwater = np.array([[2500.0, 5000.0], [7500.0, 5000.0]], float)

geodata = GeoData.from_planar(
    [(outer, [])],
    constraints=[{"geometry": breakwater, "tag": "breakwater"}],
)
edgefx = EdgeFx(
    geodata,
    h0=800.0,
    max_el=2000.0,
    grade=0.2,
    grid_spacing=200.0,   # resolve the refinement zone on the sizing grid
    refinements=[RefinementZone(port, 250.0, 500.0, kind="polygon", tag="port")],
)
mesh = MeshGen(geodata, edgefx, max_iter=10, seed=42).generate()
print(mesh.constraint_groups[0].tag, mesh.constraint_edges.shape)
print(edgefx.scale_factor(np.array([0.0, 0.0])))  # 1.0 for planar domains
```

![v0.2.0 refinement, constraints, and projection scale showcase](https://raw.githubusercontent.com/dhava-gautama/oceanmesh-rs/main/docs/images/refinement_constraints_scale_showcase.png)

*v0.2.0 showcase (`examples/refinement_constraints_showcase.py`): Sunda/Banten fixture mesh with a 350 m port refinement polygon, a 200 m channel corridor, and a tagged breakwater constraint (red), plus the wide-domain stereographic scale-factor check where center and outer-corner geodesic edge lengths match `h0 = 40 km`.*

### Public data and showcase examples

Never commit raw bathymetry/coastline datasets; fetch them reproducibly on your machine:

```bash
python examples/fetch_public_data.py --region sunda    # GEBCO_2020 + GSHHG -> data/processed
python examples/fetch_public_data.py --region banten
python examples/fetch_public_data.py --region sunda_banten   # small fixture in tests/fixtures

python examples/sunda_strait_mesh.py --resolution medium
python examples/banten_coastal_mesh.py --resolution medium

# High-resolution DEMNAS + BATNAS topobathy mesh from local tile sources:
python examples/merak_anyer_demnas.py --demnas-dir /path/to/DEMNAS --batnas-dir /path/to/BATNAS

# v0.2.0 refinement zones + breakwater constraint + wide-domain scale check:
python examples/refinement_constraints_showcase.py
```

The fetch helper supports GSHHG shorelines, GEBCO_2020 subsets via NOAA CoastWatch ERDDAP, local/remote SRTM15+ NetCDF, BATNAS GeoTIFF (clipped and vertically standardized), and OSM coastline ways via Overpass. Processed outputs are standardized to land GeoJSON plus north-up float32 bed-elevation GeoTIFF (metres, positive up). The Merak–Anyer DEMNAS example reads local DEMNAS tiles (or a VRT/glob) from `--demnas-dir`/`DEMNAS_DIR` and BATNAS from `--batnas-dir`/`BATNAS_DIR`. The repository commits only the small `sunda_banten` fixture (`tests/fixtures/`, ~50 KB), the fetch script, and showcase figures.

### Command-line tool

Prebuilt `oceanmesh` binaries for Linux (x86_64/aarch64), macOS (x86_64/arm64), and Windows x64 are attached to each [GitHub Release](https://github.com/dhava-gautama/oceanmesh-rs/releases); alternatively build from source with `cargo build --release -p oceanmesh-cli`.

```bash
oceanmesh generate config.toml --out-dir out
oceanmesh info out/mesh.fort.14
oceanmesh validate out/mesh.gr3
oceanmesh convert out/mesh.fort.14 out/mesh.2dm
```

`generate` reads TOML or JSON configs (polygons, holes, open boundaries, sizing options, `[[refinements]]` zones, `[[constraints]]` breaklines, optional elevation grid or constant depth, output formats including `fort14`, `gr3`, `2dm`, `msh`, `swan`, `mesh`, `triangle`, `fvcom`, and `ww3obc`). See [`docs/API.md`](https://github.com/dhava-gautama/oceanmesh-rs/blob/main/docs/API.md) for the schema. CF/UGRID NetCDF output is available through the Python `Mesh.write_ugrid` API. From a source checkout run `cargo run -p oceanmesh-cli -- --help`.

## Sunda Strait / Banten benchmarks

Recorded with full GEBCO_2020 15″ bathymetry and full-resolution GSHHG land polygons. Hardware metadata is captured in [`benchmarks/results/benchmarks.json`](https://github.com/dhava-gautama/oceanmesh-rs/blob/main/benchmarks/results/benchmarks.json): AMD Ryzen 7 8700F 8-Core Processor (8 logical vCPUs), 5.8 GB RAM, Linux kernel 6.6.114.1-microsoft-standard-WSL2 (x86_64), Python 3.12.3, rustc 1.85.0, release profile (`lto = thin`, `codegen-units = 1`). Each case runs in a fresh subprocess; peak RSS comes from `getrusage(RUSAGE_SELF)`. MeshGen wall time covers boundary resampling, Poisson placement, constrained DistMesh relaxation, cleanup, topology validation, and bathymetry interpolation.

| Region | Resolution | h0 (m) | Data source | Nodes | Elements | MeshGen wall (s) | Throughput (elem/s) | Peak RSS (MB) | Min angle (°) | Median min angle (°) | Mean quality | Valid |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Banten | coarse | 1500 | GEBCO_2020 + GSHHG | 2,903 | 5,220 | 0.137 | 38,013 | 197.7 | 21.16 | 49.54 | 0.948 | yes |
| Banten | medium | 800 | GEBCO_2020 + GSHHG | 7,399 | 13,612 | 0.467 | 29,132 | 203.0 | 21.28 | 49.57 | 0.950 | yes |
| Banten | high | 350 | GEBCO_2020 + GSHHG | 22,451 | 41,985 | 1.984 | 21,160 | 234.6 | 20.72 | 49.86 | 0.953 | yes |
| Sunda Strait | coarse | 1500 | GEBCO_2020 + GSHHG | 4,361 | 7,743 | 0.226 | 34,253 | 199.2 | 21.24 | 49.17 | 0.945 | yes |
| Sunda Strait | medium | 800 | GEBCO_2020 + GSHHG | 10,784 | 19,568 | 0.743 | 26,320 | 205.2 | 21.86 | 49.58 | 0.949 | yes |
| Sunda Strait | high | 350 | GEBCO_2020 + GSHHG | 32,082 | 59,422 | 3.314 | 17,932 | 244.8 | 21.36 | 49.85 | 0.952 | yes |
| Merak–Anyer | high | 60 | DEMNAS + BATNAS | 16,870 | 31,053 | 1.652 | 18,797 | 161.7 | 23.69 | 49.45 | 0.949 | yes |

The Merak–Anyer DEMNAS + BATNAS topobathy preset windows 49 DEMNAS tiles and 4 BATNAS sources to a 0.00035° grid on the 0 m contour (`h0 = 60 m` → `max_el = 3000 m`), taking 0.18 s to smooth to `rx0 = 0.25` with `CFL dt = 1.13 s`. Full record in [`benchmarks/results/topobathy_benchmarks.md`](https://github.com/dhava-gautama/oceanmesh-rs/blob/main/benchmarks/results/topobathy_benchmarks.md).

Every preset has minimum angle above 20° with 100% positive areas and valid 2-manifold topology. Full records and reproduction instructions are in [`benchmarks/README.md`](https://github.com/dhava-gautama/oceanmesh-rs/blob/main/benchmarks/README.md). An isolated install attempt against `CHLNDDEV/oceanmesh` (CGAL) on the same benchmark host is documented in [`benchmarks/results/comparison.md`](https://github.com/dhava-gautama/oceanmesh-rs/blob/main/benchmarks/results/comparison.md): there is no PyPI distribution for that environment and the source build fails without GMP/MPFR development libraries and CGAL/Boost headers, so no comparison numbers are reported.

![Benchmark runtime, throughput, and quality](https://raw.githubusercontent.com/dhava-gautama/oceanmesh-rs/main/docs/images/benchmark_plot.png)

### Mesh visuals

![Banten coastal mesh](https://raw.githubusercontent.com/dhava-gautama/oceanmesh-rs/main/docs/images/banten_coastal_mesh.png)

*Banten coastal waters example mesh (6,788 nodes, 12,454 elements, minimum angle 21.51°) showing the northern Java Sea shelf and southern Sunda Strait bathymetry transition.*

![Sunda Strait size function](https://raw.githubusercontent.com/dhava-gautama/oceanmesh-rs/main/docs/images/sunda_strait_size_function.png)

*Gradient-limited EdgeFx size function (shoreline-distance + M2 wavelength components) on the Sunda Strait domain.*

Quality distributions and further diagnostics are written by the examples to `examples/output/`; a sample is committed at [`docs/images/sunda_strait_quality.png`](https://raw.githubusercontent.com/dhava-gautama/oceanmesh-rs/main/docs/images/sunda_strait_quality.png).

## Quality invariants and tests

Every generated mesh is checked against hard invariants in Rust (`proptest`) and Python (`pytest` + `hypothesis`):

- 100% strictly positive triangle signed areas (CCW orientation, no inverted or zero-area elements).
- 2-manifold topology: every edge shared by 1 or 2 triangles, no duplicate vertices, no isolated nodes, closed watertight boundary loops.
- Gradient-limited size functions: `|h_i − h_j| <= grade * distance_ij` across every adjacent grid edge.
- Mainland/island boundary slivers removed deterministically; crossing-safe boundary resampling drops sub-grid islands without creating self-intersecting rings; Sunda/Banten regression fixtures require `min_angle >= 20°` (Merak–Anyer topobathy preset reaches 23.7°).
- `rx0` / `CFL dt` diagnostics and deterministic, boundary-safe `smooth_bathymetry` convergence (`rx0 <= max_rx0`, finite `cfl_dt > 0`, dry nodes and topology preserved) in Rust unit + `proptest` and `pytest`.
- Windowed multi-tile, directory, glob, and VRT raster ingestion, topobathy smoothstep blending, and 0 m / +10 m contour-domain extraction in `tests/test_rasters.py` (validated on DEMNAS + BATNAS tiles).
- Byte-for-byte deterministic output for a fixed seed.
- Lossless round-trips for ADCIRC `fort.14`, SCHISM `.gr3`, and SMS `.2dm`.
- Model-exporter schema and round-trip tests for UGRID 1.0, FVCOM, MIKE 21, Triangle `.node`/`.ele`, WW3 open boundaries, and Gmsh tags.
- Independent third-party reader validation (`tests/test_third_party_readers.py`): CF/UGRID 1.0 parsed and topology-checked with `xugrid` (and `uxarray` when installed), Gmsh 2.2 `.msh` read with `meshio` (nodes, triangles, boundary lines, physical tags), and strict independent parsers/schema assertions for SMS `.2dm`, ADCIRC `fort.14`, SCHISM `.gr3`, FVCOM, MIKE 21, Triangle, WW3 `.obc`, and SWAN boundaries.
- Localized refinement zones (polygon/polyline `h_target` and transition buffers with global gradient limits), hard constraint preservation through relaxation/cleanup with tagged groups, and wide-domain true geodesic edge-length accuracy under stereographic scale correction (`tests/test_v02_features.py`, Rust `proptest`/unit tests, and CLI `generate` integration tests).
- CLI integration tests for `generate` (TOML/JSON), `info`, `validate`, and `convert` (including new ASCII formats).

Run locally:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
pytest -q
ruff format --check python tests examples benchmarks .github/wheel_smoke.py
ruff check python tests examples benchmarks .github/wheel_smoke.py
mypy python/oceanmesh_rs
```

## Workspace layout

| Path | Contents |
| --- | --- |
| `crates/oceanmesh-core` | Pure-Rust geometry, sizing, mesher, cleanup, validation, I/O |
| `crates/oceanmesh-py` | `PyO3`/NumPy bindings (`oceanmesh_rs._core`) |
| `crates/oceanmesh-cli` | `oceanmesh` CLI (`generate`, `info`, `validate`, `convert`) |
| `python/oceanmesh_rs` | `GeoData`, `EdgeFx`, `MeshGen`, `Mesh`, plotting, exports |
| `examples/` | Data fetch helper + Sunda Strait, Banten, Merak–Anyer DEMNAS/BATNAS, Colab quickstart notebook, and v0.2.0 refinement/constraint showcase |
| `benchmarks/` | Sunda/Banten + DEMNAS topobathy benchmark runners, recorded JSON/Markdown, comparison notes, plot |
| `docs/API.md` | API reference and CLI config schema |
| `tests/` | Python tests, property tests, third-party reader validation, small real fixture |
| `.github/workflows/` | CI, cross-platform wheels, tagged releases |

## License and citations

Licensed under the **MIT License** (see [`LICENSE`](https://github.com/dhava-gautama/oceanmesh-rs/blob/main/LICENSE)). Citation metadata is in [`CITATION.cff`](https://github.com/dhava-gautama/oceanmesh-rs/blob/main/CITATION.cff).

The pipeline and coastal heuristics follow the ideas of OceanMesh2D and DistMesh. This is an original clean-room Rust/Python implementation; no GPL MATLAB code is copied or translated.

- Roberts, K. J., Pringle, W. J., & Westerink, J. J. (2019). *OceanMesh2D: User-guided design of locally anisotropic 2D triangular meshes for coastal ocean modeling.* Geoscientific Model Development, 12, 2429–2453. https://doi.org/10.5194/gmd-12-2429-2019
- Persson, P.-O., & Strang, G. (2004). *A simple mesh generator in MATLAB.* SIAM Review, 46(2), 329–345. https://doi.org/10.1137/S0036144503429121
- Wessel, P., & Smith, W. H. F. (1996). *A global self-consistent, hierarchical, high-resolution shoreline database.* JGR Solid Earth, 101(B4), 8741–8743. (GSHHG shoreline data)
- GEBCO Compilation Group (2020). *GEBCO_2020 Grid.* https://doi.org/10.5285/a29c5465-b138-234d-e053-6c86abc040b9

See [`CONTRIBUTING.md`](https://github.com/dhava-gautama/oceanmesh-rs/blob/main/CONTRIBUTING.md) for development setup, clean-room rules, and the release process.
