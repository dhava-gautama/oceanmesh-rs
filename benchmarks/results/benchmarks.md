# oceanmesh-rs benchmark results

Generated: 2026-12-27T05:57:01Z

- OS kernel: `Linux 6.6.114.1-microsoft-standard-WSL2` (x86_64)
- CPU: `AMD Ryzen 7 8700F 8-Core Processor` (8 logical vCPUs)
- Memory: 5.8 GB
- Python: `3.12.3`
- rustc: `rustc 1.85.0 (4d91de4e4 2025-02-17)`
- oceanmesh_rs: `0.1.0`
- Rust profile: `release (lto = thin, codegen-units = 1)`

| Region | Resolution | h0 (m) | Data | Nodes | Elements | MeshGen wall (s) | Throughput (elem/s) | Peak RSS (MB) | Min angle (deg) | Median min angle (deg) | Mean quality | Valid |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| banten | coarse | 1500 | full | 2,903 | 5,220 | 0.137 | 38,013 | 197.7 | 21.16 | 49.54 | 0.948 | yes |
| banten | medium | 800 | full | 7,399 | 13,612 | 0.467 | 29,132 | 203.0 | 21.28 | 49.57 | 0.950 | yes |
| banten | high | 350 | full | 22,451 | 41,985 | 1.984 | 21,160 | 234.6 | 20.72 | 49.86 | 0.953 | yes |
| sunda | coarse | 1500 | full | 4,361 | 7,743 | 0.226 | 34,253 | 199.2 | 21.24 | 49.17 | 0.945 | yes |
| sunda | medium | 800 | full | 10,784 | 19,568 | 0.743 | 26,320 | 205.2 | 21.86 | 49.58 | 0.949 | yes |
| sunda | high | 350 | full | 32,082 | 59,422 | 3.314 | 17,932 | 244.8 | 21.36 | 49.85 | 0.952 | yes |

Notes:

- `MeshGen wall` is the end-to-end `MeshGen.generate()` time (constrained
  DistMesh relaxation, cleanup, topology validation, and bathymetry
  interpolation). `GeoData` loading and `EdgeFx` sizing are timed separately
  in `benchmarks.json`.
- `Throughput` = elements / MeshGen wall seconds.
- `Peak RSS` is measured per case in a fresh subprocess via `getrusage`.
- Domains use the full GEBCO_2020 / GSHHG data fetched by
  `examples/fetch_public_data.py` when present; otherwise the clipped
  repository fixture is used and labelled `fixture`.

