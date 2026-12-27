# oceanmesh-rs benchmark results

Generated: 2026-12-27T00:51:58Z

- OS kernel: `Linux 6.6.114.1-microsoft-standard-WSL2` (x86_64)
- CPU: `AMD Ryzen 7 8700F 8-Core Processor` (8 logical vCPUs)
- Memory: 5.8 GB
- Python: `3.12.3`
- rustc: `rustc 1.85.0 (4d91de4e4 2025-02-17)`
- oceanmesh_rs: `0.1.0`
- Rust profile: `release (lto = thin, codegen-units = 1)`

| Region | Resolution | h0 (m) | Data | Nodes | Elements | MeshGen wall (s) | Throughput (elem/s) | Peak RSS (MB) | Min angle (deg) | Median min angle (deg) | Mean quality | Valid |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| banten | coarse | 1500 | full | 2,902 | 5,214 | 0.124 | 42,034 | 161.6 | 21.16 | 49.51 | 0.948 | yes |
| banten | medium | 800 | full | 7,397 | 13,599 | 0.488 | 27,865 | 166.9 | 21.28 | 49.56 | 0.949 | yes |
| banten | high | 350 | full | 22,446 | 41,974 | 2.175 | 19,300 | 198.5 | 20.72 | 49.86 | 0.953 | yes |
| sunda | coarse | 1500 | full | 4,359 | 7,736 | 0.237 | 32,574 | 162.5 | 21.54 | 49.10 | 0.945 | yes |
| sunda | medium | 800 | full | 10,780 | 19,555 | 0.736 | 26,574 | 169.2 | 21.86 | 49.59 | 0.949 | yes |
| sunda | high | 350 | full | 32,082 | 59,414 | 3.318 | 17,906 | 208.7 | 21.36 | 49.84 | 0.952 | yes |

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

