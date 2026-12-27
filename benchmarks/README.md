# oceanmesh-rs benchmarks

`run_benchmarks.py` measures end-to-end mesh generation on the Sunda Strait
and Banten coastal domains at coarse (`h0 = 1500 m`), medium (`h0 = 800 m`),
and high (`h0 = 350 m`) resolutions. Every case includes multiple islands and
the real shallow-shelf to deep-trench bathymetry transition.

## Reproduce

Run on any machine with Rust 1.85+, Python 3.10–3.13, and enough RAM for the
chosen resolution (the recorded high-resolution cases peak below 210 MB RSS):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python examples/fetch_public_data.py --region sunda
python examples/fetch_public_data.py --region banten
python benchmarks/run_benchmarks.py --data auto --plot --summary
```

Each benchmark case runs in a fresh Python subprocess so peak RSS comes from
`getrusage(RUSAGE_SELF)` for that case. Recorded artifacts live in
`benchmarks/results/`:

- `benchmarks.json` — full records (environment, phase timings, parameters, quality, topology)
- `benchmarks.md` — Markdown table
- `benchmark_plot.png` — runtime/throughput/quality chart

## Metadata policy

Only reproducible hardware and runtime fields are recorded: CPU model,
logical vCPU count, RAM, OS kernel/architecture, Python version, rustc
version, oceanmesh-rs version, and Rust release profile. The runner calls
`assert_metadata_clean()` before writing JSON or Markdown and refuses to emit
artifacts containing IPv4-shaped tokens (other than the collected OS kernel
string), local filesystem paths, `user@host` tokens, usernames, or hostnames.

Pass `--data fixture` for a quick check with the committed clipped fixture, or
`--region sunda --resolution medium` to run a single case.
