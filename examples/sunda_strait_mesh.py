#!/usr/bin/env python3
"""Generate a Sunda Strait (Selat Sunda) multi-island coastal mesh.

The domain spans the strait between Sumatra and Java, including Sangiang,
Panaitan and the Krakatau archipelago, with shallow Java Sea / Banten shelf
waters in the north and the deep Indian Ocean in the south-west.

Data: run ``examples/fetch_public_data.py --region sunda`` first for the full
GEBCO + GSHHG dataset in ``data/processed``. If it is absent, the script falls
back to the committed clipped fixture in ``tests/fixtures``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from common import REPO_ROOT, resolve_region, run_showcase

FALLBACK_BBOX = (105.05, -6.95, 106.65, -5.70)
FIXTURE_LAND = REPO_ROOT / "tests" / "fixtures" / "sunda_banten_land.geojson"
FIXTURE_BATHY = REPO_ROOT / "tests" / "fixtures" / "sunda_banten_bathy.tif"

PRESETS = {
    "coarse": {"h0": 1500.0, "max_el": 5000.0, "max_iter": 12},
    "medium": {"h0": 800.0, "max_el": 3500.0, "max_iter": 14},
    "high": {"h0": 350.0, "max_el": 2200.0, "max_iter": 16},
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", choices=sorted(PRESETS), default="medium")
    parser.add_argument("--h0", type=float, help="override minimum edge length (m)")
    parser.add_argument("--max-el", type=float, help="override maximum edge length (m)")
    parser.add_argument("--wl", type=float, default=60.0, help="elements per M2 wavelength")
    parser.add_argument("--dis", type=float, default=0.12, help="shoreline-distance growth rate")
    parser.add_argument("--grade", type=float, default=0.20, help="maximum size-function gradient")
    parser.add_argument("--max-iter", type=int, help="override relaxation iterations")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=str(REPO_ROOT / "examples" / "output" / "sunda"))
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    preset = PRESETS[args.resolution]
    bbox, land_path, bathy_path, label = resolve_region("sunda", FALLBACK_BBOX)
    if not land_path.exists():
        land_path, bathy_path = FIXTURE_LAND, FIXTURE_BATHY
        bbox, label = FALLBACK_BBOX, "clipped Sunda/Banten fixture in tests/fixtures"
    # If the full Sunda dataset is absent, use the fixture bbox instead of the
    # wider public-data bbox so the fixture files cover the requested domain.
    if "fixture" in label:
        bbox = FALLBACK_BBOX

    h0 = args.h0 if args.h0 is not None else preset["h0"]
    max_el = args.max_el if args.max_el is not None else preset["max_el"]
    max_iter = args.max_iter if args.max_iter is not None else preset["max_iter"]
    run_showcase(
        region="sunda",
        stem="sunda_strait",
        title="Sunda Strait (Selat Sunda) multi-island mesh",
        bbox=bbox,
        land_path=land_path,
        bathy_path=bathy_path,
        data_label=label,
        h0=h0,
        max_el=max_el,
        wl=args.wl,
        dis=args.dis,
        grade=args.grade,
        max_iter=max_iter,
        seed=args.seed,
        out_dir=Path(args.out),
        make_plots=not args.no_plots,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
