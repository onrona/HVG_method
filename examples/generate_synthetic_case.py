"""Standalone CLI to (re)generate the synthetic example overpass under
examples/data/, without running the retrieval (see run_example.py for that).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from synthetic_data import generate_synthetic_overpass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=str, default=str(Path(__file__).resolve().parent / "data"))
    parser.add_argument("--station-lat", type=float, default=52.3)
    parser.add_argument("--station-lon", type=float, default=4.8)
    parser.add_argument("--pblh-true-m", type=float, default=1800.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    aebd_path, afm_path = generate_synthetic_overpass(
        args.output_dir,
        station_lat=args.station_lat,
        station_lon=args.station_lon,
        pblh_true_m=args.pblh_true_m,
        seed=args.seed,
    )
    print(f"A-EBD: {aebd_path}")
    print(f"A-FM:  {afm_path}")


if __name__ == "__main__":
    main()
