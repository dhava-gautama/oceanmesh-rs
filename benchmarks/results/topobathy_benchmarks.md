# oceanmesh-rs DEMNAS topobathy benchmark results

Generated: 2026-12-27T13:11:12Z

- OS kernel: `Linux 6.6.114.1-microsoft-standard-WSL2` (x86_64)
- CPU: `AMD Ryzen 7 8700F 8-Core Processor` (8 logical vCPUs)
- Memory: 5.8 GB
- Python: `3.12.3`
- rustc: `rustc 1.85.0 (4d91de4e4 2025-02-17)`
- oceanmesh_rs: `0.3.0`
- Rust profile: `release (lto = thin, codegen-units = 1)`

| Region | Resolution | h0 (m) | Sources | Nodes | Elements | GeoData (s) | MeshGen wall (s) | Smooth (s) | Throughput (elem/s) | Peak RSS (MB) | Min angle (deg) | Median min angle (deg) | rx0 | CFL dt (s) | Mean quality | Valid |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| merak_anyer_demnas | high | 60 | 49 DEMNAS + 4 BATNAS | 16,870 | 31,053 | 3.962 | 1.898 | 0.180 | 16,362 | 163.4 | 23.69 | 49.45 | 0.25 | 1.13 | 0.949 | yes |
| merak_port_nested | merak_port | 900 | 49 DEMNAS + 4 BATNAS | 5,487 | 10,205 | 6.231 | 1.093 | 0.026 | 9,338 | 251.0 | 14.94 | 49.16 | 0.25 | 1.43 | 0.941 | yes |

Notes:

- Raw DEMNAS/BATNAS tiles are read windowed and decimated to the configured
  raster resolution; the domain is the 0 m blended topobathy contour.
- `MeshGen wall` is `MeshGen.generate()`; bathymetry smoothing runs
  afterwards and is timed separately. `rx0` and `CFL dt` are reported after
  smoothing (`rx0 <= max_rx0 = 0.25`, `CFL dt` from the shortest edge and
  maximum depth).
- `Peak RSS` is measured per case in a fresh subprocess via `getrusage`.
- `merak_port_nested` adds nested 35 m (port basin) and 140 m (ferry corridor)
  refinement patches, named open boundaries, a breakwater PSLG constraint, and
  finite-volume orthogonality optimization before bathymetry smoothing.

