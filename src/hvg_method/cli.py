"""Command-line entry point: ``hvg-retrieve``."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from .config import HVGConfig, load_config
from .pipeline import case_result_to_rows, process_overpass, rejected_case_row, run_batch, write_results
from .preprocessing import CloudScreeningRejection, CollocationError
from .pipeline import NoCandidateError

LOGGER = logging.getLogger("hvg_method")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hvg-retrieve",
        description="Hybrid Variance-Gradient PBLH retrieval from EarthCARE ATLID A-EBD/A-FM products.",
    )
    parser.add_argument("--config", type=str, default=None, help="Path to a YAML config file (defaults to the packaged config/default_config.yaml).")
    parser.add_argument("--output", type=str, required=True, help="Path to the combined output file.")
    parser.add_argument("--output-format", choices=("csv", "parquet"), default=None, help="Overrides output.format from the config.")
    parser.add_argument(
        "--figures-dir", type=str, default=None,
        help="Directory for per-case summary figures (see output.save_summary_figures in the config). "
             "Defaults to a 'figures' subdirectory next to --output.",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable INFO-level logging.")

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--manifest", type=str, help="CSV with columns aebd_path, reference_lat, reference_lon, and optionally afm_path, case_id.")
    mode.add_argument("--aebd", type=str, help="Process a single A-EBD file instead of a manifest.")

    parser.add_argument("--afm", type=str, default=None, help="A-FM file for --aebd mode (optional, enables cloud screening).")
    parser.add_argument("--reference-lat", type=float, default=None, help="Reference latitude for --aebd mode.")
    parser.add_argument("--reference-lon", type=float, default=None, help="Reference longitude for --aebd mode.")
    parser.add_argument("--case-id", type=str, default=None, help="Case identifier for --aebd mode (defaults to the A-EBD filename).")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s | %(message)s")

    config = load_config(args.config)
    output_format = args.output_format or config.output.format
    figures_dir = args.figures_dir or (Path(args.output).parent / "figures" if config.output.save_summary_figures else None)

    if args.manifest is not None:
        manifest = pd.read_csv(args.manifest)
        results = run_batch(manifest, config, figures_dir=figures_dir)
    else:
        if args.reference_lat is None or args.reference_lon is None:
            parser.error("--reference-lat and --reference-lon are required with --aebd.")
        case_id = args.case_id or Path(args.aebd).stem
        try:
            result = process_overpass(
                aebd_path=args.aebd,
                afm_path=args.afm,
                reference_lat=args.reference_lat,
                reference_lon=args.reference_lon,
                config=config,
                case_id=case_id,
                figures_dir=figures_dir,
            )
            rows = case_result_to_rows(result, include_unselected=config.output.include_unselected_candidates)
        except (CollocationError, CloudScreeningRejection, NoCandidateError) as exc:
            LOGGER.warning("case=%s rejected: %s", case_id, exc)
            rows = [rejected_case_row(case_id, args.reference_lat, args.reference_lon, str(exc))]
        results = pd.DataFrame(rows)

    write_results(results, args.output, output_format=output_format)
    LOGGER.info("Wrote %d row(s) to %s", len(results), args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
