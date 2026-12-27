# Comparison with CHLNDDEV/oceanmesh

An isolated side-by-side benchmark against
[`CHLNDDEV/oceanmesh`](https://github.com/CHLNDDEV/oceanmesh) was attempted on
the same benchmark host (Linux x86_64, Python 3.12.3) using a dedicated virtual
environment with no shared dependencies with `oceanmesh-rs`.

## Isolated environment and install attempts

```bash
python3 -m venv /tmp/venv_oceanmesh_compare
/tmp/venv_oceanmesh_compare/bin/pip install --upgrade pip
/tmp/venv_oceanmesh_compare/bin/pip install --no-cache-dir oceanmesh
```

Result: no distribution is available on PyPI for this environment:

```text
ERROR: Could not find a version that satisfies the requirement oceanmesh (from versions: none)
ERROR: No matching distribution found for oceanmesh
```

Installing directly from the upstream repository:

```bash
/tmp/venv_oceanmesh_compare/bin/pip install --no-cache-dir \
  "oceanmesh @ git+https://github.com/CHLNDDEV/oceanmesh.git"
```

The source build clones and compiles the C++17 extensions, but fails while
linking the `_HamiltonJacobi` extension:

```text
x86_64-linux-gnu-g++ ... -c oceanmesh/cpp/HamiltonJacobi.cpp ...
x86_64-linux-gnu-g++ ... -lgmp -lmpfr -o build/lib.../_HamiltonJacobi...
/usr/bin/ld: cannot find -lgmp: No such file or directory
/usr/bin/ld: cannot find -lmpfr: No such file or directory
error: command '.../g++' failed with exit status 1
building wheel for oceanmesh (pyproject.toml): finished with status 'error'
Failed to build oceanmesh
```

## Environment friction

- Only the runtime libraries `libgmp.so.10` and `libmpfr.so.6` are present; the
  GMP and MPFR development packages (`-lgmp`, `-lmpfr`, headers) are not
  installed.
- CGAL and Boost headers are also absent, and the host has no conda/micromamba
  or package-manager privileges for installing system development packages.
- `CHLNDDEV/oceanmesh` is a Python/C++ binding around CGAL; without those
  system development libraries no wheel or source build can be produced in an
  isolated Python environment.

No node, element, timing, or quality numbers are reported for
`CHLNDDEV/oceanmesh` because it could not be installed or built on the benchmark
host. The identical Sunda Strait/Banten domains and the high-resolution
Merak–Anyer DEMNAS + BATNAS topobathy preset are benchmarked for
`oceanmesh-rs` in [`benchmarks.md`](benchmarks.md) and
[`topobathy_benchmarks.md`](topobathy_benchmarks.md).
