# Contributing to oceanmesh-rs

Thanks for helping improve `oceanmesh-rs`! The project is a clean-room Rust +
Python implementation of feature-driven unstructured coastal meshing inspired
by OceanMesh2D and DistMesh.

## Ground rules

1. **Clean-room implementation.** Read OceanMesh2D source/docs to learn
   algorithms and conventions, but keep any GPL reference checkout outside this
   repository and never copy or mechanically translate its code. By
   contributing you agree your changes are licensed under `MIT OR Apache-2.0`.
2. **Pure Rust core.** `oceanmesh-core` must have zero C/C++/CGAL/GDAL system
   dependencies and no network access. Geospatial file I/O belongs in the
   Python layer (`rasterio`, `pyogrio`, `shapely`, `pyproj`).
3. **Keep it simple.** Prefer small composable modules and clear data flow
   (`GeoData -> EdgeFx -> MeshGen -> Mesh`). Legacy MATLAB-only ADCIRC
   utilities (`fort.13`/`fort.15`, weirs, SAL) are intentionally out of scope
   until after v1.0.
4. **No large datasets in git.** Raw GEBCO/SRTM15+/BATNAS/GSHHG/OSM downloads
   stay untracked (`data/`). Only small clipped fixtures in `tests/fixtures/`
   and reproducible fetch scripts belong in the repository.

## Development setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip maturin
pip install -e ".[dev]"
# or, during Rust/Python iteration:
maturin develop --release
```

Run the complete local quality gate:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
pytest -q
ruff format --check python tests examples benchmarks
ruff check python tests examples benchmarks
mypy python/oceanmesh_rs
```

You can also test the CLI:

```bash
cargo run -p oceanmesh-cli -- generate config.toml --out-dir out
cargo run -p oceanmesh-cli -- info out/mesh.fort.14
cargo run -p oceanmesh-cli -- validate out/mesh.2dm
```

## Project layout

| Path | Purpose |
| --- | --- |
| `crates/oceanmesh-core` | Pure-Rust geometry, sizing, mesher, cleanup, I/O |
| `crates/oceanmesh-py` | PyO3/NumPy bindings exposed as `oceanmesh_rs._core` |
| `crates/oceanmesh-cli` | Standalone `oceanmesh` binary (`generate`, `info`, `validate`, `convert`) |
| `python/oceanmesh_rs` | Pythonic geospatial API, plotting, exports |
| `tests/` | Rust-independent Python tests + hypothesis properties; `tests/fixtures/` small real data |
| `examples/` | Public-data fetch helper and Sunda Strait / Banten showcase scripts |
| `benchmarks/` | Reproducible benchmark runner and recorded results |
| `docs/` | API reference and design notes |

## Tests and new features

- Add a unit test for every bug fix and a property test when a new geometric
  invariant is introduced. Hard invariants: strictly positive triangle areas,
  2-manifold edges, watertight boundary loops, gradient-limited size fields
  (`|grad h| <= grade`), Sunda/Banten minimum angle >= 20 deg, deterministic
  output for a fixed seed, lossless `fort.14`, `.gr3`, `.2dm` round-trips, and
  CLI `generate` integration coverage.
- Keep analytical fixtures (annulus, synthetic strait) fast so the default
  test suite stays under a few seconds.
- Run `ruff format` before committing Python changes.
- Benchmark artifacts must stay free of usernames, hostnames, IP addresses,
  and local filesystem paths; `benchmarks/run_benchmarks.py` enforces this.

## Releasing

1. Update versions in `Cargo.toml` (`[workspace.package]`), `pyproject.toml`,
   and `CITATION.cff`.
2. Update `README.md` benchmark tables if performance/quality changed.
3. Tag `vX.Y.Z` and push the tag. `.github/workflows/release.yml` builds
   wheels on Linux/macOS/Windows for Python 3.10–3.13, publishes to PyPI via
   trusted publishing, publishes crates to crates.io when
   `CARGO_REGISTRY_TOKEN` is configured, and attaches wheel artifacts to the
   GitHub release.
4. Configure PyPI trusted publishing for the `pypi` environment and add the
   `CARGO_REGISTRY_TOKEN` repository secret before the first release.

## Reporting issues

Include the Python/Rust versions, the platform, a minimal reproducer or
fixture description, and the output of `mesh.validate()` / `mesh.quality()`
when reporting mesh problems.
