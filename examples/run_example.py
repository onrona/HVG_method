"""Runs the full HVG pipeline on a synthetic, self-generated EarthCARE
overpass, so the method can be seen working end to end without needing
access to ESA's MAAP platform.

Usage (from the repository root, with hvg_method installed):

    python examples/run_example.py

To run on real data instead, point ``hvg-retrieve`` (see README.md) at a
real A-EBD/A-FM file pair downloaded from MAAP.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from synthetic_data import generate_synthetic_overpass

from hvg_method import load_config, process_overpass, write_results
from hvg_method.pipeline import case_result_to_rows

EXAMPLE_DIR = Path(__file__).resolve().parent
STATION_LAT = 52.3
STATION_LON = 4.8
TRUE_PBLH_M = 1800.0


def main() -> None:
    data_dir = EXAMPLE_DIR / "data"
    output_dir = EXAMPLE_DIR / "output"

    # n_profiles is larger than the generator's own default (41) purely so the summary figure's
    # quicklook panel (+/-60s of context around the reference point, by default) has more than
    # just the ~31-profile analysis window to show; it has no effect on the retrieval itself.
    aebd_path, afm_path = generate_synthetic_overpass(
        data_dir, station_lat=STATION_LAT, station_lon=STATION_LON, pblh_true_m=TRUE_PBLH_M, n_profiles=900
    )
    print(f"Synthetic overpass written to {data_dir}")

    config = load_config()  # packaged defaults, matching the manuscript
    config.output.save_summary_figures = True
    figures_dir = output_dir / "figures"
    result = process_overpass(
        aebd_path=aebd_path,
        afm_path=afm_path,
        reference_lat=STATION_LAT,
        reference_lon=STATION_LON,
        config=config,
        case_id="synthetic_example",
        figures_dir=figures_dir,
    )

    print()
    print(f"Synthetic ground truth PBLH:  {TRUE_PBLH_M:.0f} m")
    print(f"HVG selected PBLH:            {result.selected_pblh_m:.0f} m  "
          f"(profile offset {result.selected.profile_offset}, "
          f"consensus score {result.selected.consensus_score})")
    print(f"Monte Carlo median PBLH:      {result.monte_carlo.median_m:.0f} m  "
          f"(16-84th percentile: {result.monte_carlo.lower_percentile_m:.0f}-"
          f"{result.monte_carlo.upper_percentile_m:.0f} m, n_valid={result.monte_carlo.n_valid})")
    print(f"Selected profile location:    lat={result.selected_profile_latitude:.4f}, "
          f"lon={result.selected_profile_longitude:.4f}, time={result.selected_profile_time}")
    print(f"Candidate layers detected:    {len(result.candidates)}")

    output_path = output_dir / "example_result.csv"
    rows = case_result_to_rows(result, include_unselected=config.output.include_unselected_candidates)
    write_results(pd.DataFrame(rows), output_path, output_format="csv")
    print(f"\nFull candidate table written to {output_path}")
    print(f"Summary figure written to {figures_dir}")


if __name__ == "__main__":
    main()
