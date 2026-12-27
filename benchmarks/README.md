# oceanmesh-rs benchmarks

`run_benchmarks.py` measures end-to-end mesh generation on the Sunda Strait
and Banten coastal domains at coarse (`h0 = 1500 m`), medium (`h0 = 800 m`),
and high (`h0 = 350 m`) resolutions. Every case includes multiple islands and
the real shallow-shelf to deep-trench bathymetry transition.

`run_topobathy_benchmark.py` benchmarks the high-resolution Merak–Anyer
(northern Sunda Strait) DEMNAS + BATNAS topobathy preset (`h0 = 60 m`,
`max_el = 3000 m`, 0 m contour domain with a 0.0001° local raster window
around Merak Port / Pulau Merak Besar) and the nested `merak_port` preset
(regional `h0 = 900 m` → `max_el = 2800 m` with 35 m Merak Port / Pulau Merak
Besar and 140 m Merak–Bakauheni ferry-corridor refinement patches, named open
boundaries, a breakwater constraint, and FV optimization), reporting
bathymetry-smoothing, `rx0`, and `CFL dt` diagnostics.

## Reproduce

Run on any machine with Rust 1.85+, Python 3.10–3.13, and enough RAM for the
chosen resolution (the recorded high-resolution cases peak below 250 MB RSS):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python examples/fetch_public_data.py --region sunda
python examples/fetch_public_data.py --region banten
python benchmarks/run_benchmarks.py --data auto --plot --summary
```

For the DEMNAS + BATNAS topobathy preset, point the runner at local GeoTIFF
tiles, a directory, glob, or VRT (raw tiles are never committed):

```bash
export DEMNAS_DIR=/path/to/demnas_tiles
export BATNAS_DIR=/path/to/batnas_tiles
python benchmarks/run_topobathy_benchmark.py --resolution high merak_port
```

Each benchmark case runs in a fresh Python subprocess so peak RSS comes from
`getrusage(RUSAGE_SELF)` for that case. Recorded artifacts live in
`benchmarks/results/`:

- `benchmarks.json`, `benchmarks.md` — full Sunda/Banten records and summary table
- `topobathy_benchmarks.json`, `topobathy_benchmarks.md` — Merak–Anyer DEMNAS + BATNAS and nested Merak Port presets
- `benchmark_plot.png` — runtime/throughput/quality chart
- `comparison.md` — isolated `CHLNDDEV/oceanmesh` install attempt and environment friction

## Environment metadata

Recorded environment fields are limited to the CPU model, logical vCPU count,
RAM, OS kernel and architecture, Python version, rustc version, oceanmesh-rs
version, and Rust release profile.

Pass `--data fixture` for a quick check with the committed clipped fixture, or
`--region sunda --resolution medium` to run a single case.
