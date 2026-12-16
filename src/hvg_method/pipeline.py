"""End-to-end HVG retrieval: from an A-EBD/A-FM file pair and a reference
point to a representative PBLH, its Monte Carlo uncertainty, and the full
candidate set behind it.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .config import HVGConfig
from .detection import ConsensusCandidate, detect_candidates, rank_candidates
from .diagnostics import compute_normalized_var_grad
from .diffusion import adaptive_kappa, anisotropic_diffusion
from .io_earthcare import read_aebd, read_afm
from .montecarlo import MonteCarloResult, run_monte_carlo
from .preprocessing import (
    CloudScreeningRejection,
    CollocationError,
    apply_cloud_screening,
    extract_window,
    fill_gaps_and_prune,
)

LOGGER = logging.getLogger("hvg_method")


class NoCandidateError(Exception):
    """Raised when no profile in the window yields a valid PBLH candidate."""


@dataclass
class CandidateRow:
    profile_offset: int
    profile_latitude: float
    profile_longitude: float
    profile_time: object
    candidate_height_m: float
    confirmed_by_gradient: bool
    consensus_score: int
    is_selected_pblh: bool
    detected_heights_m: list[float] = field(default_factory=list)


@dataclass
class CaseResult:
    case_id: str
    aebd_path: str
    afm_path: Optional[str]
    orbit_frame: Optional[str]
    reference_latitude: float
    reference_longitude: float
    distance_to_reference_km: float
    n_profiles_in_window: int
    n_profiles_discarded_by_cloud: int
    kappa_used: float
    selected: ConsensusCandidate
    selected_profile_latitude: float
    selected_profile_longitude: float
    selected_profile_time: object
    selected_profile_elevation_m: float
    monte_carlo: MonteCarloResult
    candidates: list[CandidateRow] = field(default_factory=list)

    @property
    def selected_pblh_m(self) -> float:
        return self.selected.height_m


def process_overpass(
    aebd_path: str | Path,
    reference_lat: float,
    reference_lon: float,
    config: HVGConfig,
    afm_path: str | Path | None = None,
    case_id: str | None = None,
    rng: np.random.Generator | None = None,
    figures_dir: str | Path | None = None,
) -> CaseResult:
    """Run the full HVG retrieval for one EarthCARE overpass at one point.

    Raises :class:`~hvg_method.preprocessing.CollocationError`,
    :class:`~hvg_method.preprocessing.CloudScreeningRejection` or
    :class:`NoCandidateError` if the case must be rejected at any stage.

    When ``config.output.save_summary_figures`` is enabled, also saves a
    ``summary_figure_case_<date>.png`` under ``figures_dir`` (see
    :func:`hvg_method.visualization.save_case_summary_figure`); this requires
    matplotlib (the package's "visualization" extra), only imported here when
    the flag is actually on.
    """
    aebd = read_aebd(aebd_path)
    case_id = case_id or Path(aebd_path).stem

    window = extract_window(aebd, reference_lat, reference_lon, config.data)

    if afm_path is not None:
        afm = read_afm(afm_path)
        window = apply_cloud_screening(window, afm, config.cloud_screening)
    elif config.cloud_screening.enabled:
        LOGGER.warning("case=%s: no A-FM file given, cloud screening was skipped.", case_id)

    window = fill_gaps_and_prune(window, config.data)

    kappa = adaptive_kappa(window.backscatter, percentile=config.diffusion.kappa_percentile)
    smoothed = anisotropic_diffusion(
        window.backscatter,
        n_iterations=config.diffusion.n_iterations,
        kappa=kappa,
        step_size=config.diffusion.step_size,
        edge_stopping_function=config.diffusion.edge_stopping_function,
    )
    variance_norm, gradient_norm = compute_normalized_var_grad(
        smoothed, window.height_agl_m, variance_window_bins=config.diagnostics.variance_window_bins
    )

    candidates = detect_candidates(
        variance_norm,
        gradient_norm,
        window.height_agl_m,
        center_index=window.center_index,
        offsets=config.consensus.offsets,
        min_height_m=config.detection.min_height_m,
        max_height_m=config.detection.max_height_m,
        gradient_threshold=config.detection.gradient_confirmation_threshold,
    )
    if not candidates:
        raise NoCandidateError(f"case={case_id}: no profile in the window yielded a valid PBLH candidate.")

    ranked = rank_candidates(
        candidates,
        tolerance_m=config.consensus.tolerance_m,
        variance_matrix=variance_norm,
        gradient_matrix=gradient_norm,
        height_matrix=window.height_agl_m,
        center_index=window.center_index,
    )
    selected = next(c for c in ranked if c.is_selected)
    representative_column = window.center_index + selected.profile_offset

    monte_carlo = MonteCarloResult(0, 0, np.array([]), float("nan"), float("nan"), float("nan"), float("nan"))
    if config.monte_carlo.enabled:
        monte_carlo = run_monte_carlo(
            raw_backscatter=window.backscatter,
            uncertainty=window.uncertainty,
            height_matrix=window.height_agl_m,
            representative_column=representative_column,
            kappa=kappa,
            n_simulations=config.monte_carlo.n_simulations,
            diffusion_n_iterations=config.diffusion.n_iterations,
            diffusion_step_size=config.diffusion.step_size,
            diffusion_edge_stopping_function=config.diffusion.edge_stopping_function,
            variance_window_bins=config.diagnostics.variance_window_bins,
            min_height_m=config.detection.min_height_m,
            max_height_m=config.detection.max_height_m,
            gradient_threshold=config.detection.gradient_confirmation_threshold,
            percentiles=config.monte_carlo.uncertainty_percentiles,
            rng=rng or np.random.default_rng(config.monte_carlo.random_seed),
        )

    candidate_rows = [
        CandidateRow(
            profile_offset=c.profile_offset,
            profile_latitude=float(window.latitude[window.center_index + c.profile_offset]),
            profile_longitude=float(window.longitude[window.center_index + c.profile_offset]),
            profile_time=window.time[window.center_index + c.profile_offset],
            candidate_height_m=c.height_m,
            confirmed_by_gradient=c.confirmed_by_gradient,
            consensus_score=c.consensus_score,
            is_selected_pblh=c.is_selected,
            detected_heights_m=c.detected_heights_m,
        )
        for c in ranked
    ]

    case_result = CaseResult(
        case_id=case_id,
        aebd_path=str(aebd_path),
        afm_path=str(afm_path) if afm_path is not None else None,
        orbit_frame=window.orbit_frame,
        reference_latitude=reference_lat,
        reference_longitude=reference_lon,
        distance_to_reference_km=window.distance_to_reference_km,
        n_profiles_in_window=window.backscatter.shape[1],
        n_profiles_discarded_by_cloud=window.n_profiles_discarded_by_cloud,
        kappa_used=kappa,
        selected=selected,
        selected_profile_latitude=float(window.latitude[representative_column]),
        selected_profile_longitude=float(window.longitude[representative_column]),
        selected_profile_time=window.time[representative_column],
        selected_profile_elevation_m=float(window.surface_elevation_m[representative_column]),
        monte_carlo=monte_carlo,
        candidates=candidate_rows,
    )

    if config.output.save_summary_figures:
        if figures_dir is None:
            LOGGER.warning(
                "case=%s: output.save_summary_figures is enabled but no figures_dir was given; skipping figure.",
                case_id,
            )
        else:
            from .visualization import save_case_summary_figure

            save_case_summary_figure(
                case_id=case_id,
                orbit_frame=window.orbit_frame,
                aebd=aebd,
                window=window,
                smoothed=smoothed,
                representative_column=representative_column,
                selected=selected,
                monte_carlo=monte_carlo,
                output_dir=figures_dir,
                quicklook_half_width_seconds=config.output.quicklook_window_seconds,
                quicklook_max_height_m=config.output.quicklook_max_height_m,
            )

    return case_result


def _format_height_list(heights_m: list[float]) -> str:
    """Round each height to the nearest metre and join ascending, ``;``-separated
    (CSV-friendly: unlike a comma, ``;`` never collides with the field delimiter)."""
    return ";".join(str(round(h)) for h in heights_m)


def case_result_to_rows(result: CaseResult, include_unselected: bool = True) -> list[dict]:
    """Flatten a :class:`CaseResult` into the long-format rows written to the
    combined output file: one row per candidate (or just the selected one if
    ``include_unselected`` is False), with case-level fields repeated.
    """
    shared = {
        "case_id": result.case_id,
        "status": "ok",
        "orbit_frame": result.orbit_frame,
        "reference_latitude": result.reference_latitude,
        "reference_longitude": result.reference_longitude,
        "distance_to_reference_km": round(result.distance_to_reference_km, 3),
        "n_profiles_in_window": result.n_profiles_in_window,
        "n_profiles_discarded_by_cloud": result.n_profiles_discarded_by_cloud,
        "kappa_used": result.kappa_used,
        "selected_pblh_m": result.selected_pblh_m,
        "selected_profile_latitude": result.selected_profile_latitude,
        "selected_profile_longitude": result.selected_profile_longitude,
        "selected_profile_time": result.selected_profile_time,
        "selected_profile_elevation_m": result.selected_profile_elevation_m,
        "monte_carlo_enabled": result.monte_carlo.n_requested > 0,
        "mc_n_valid": result.monte_carlo.n_valid,
        "mc_n_requested": result.monte_carlo.n_requested,
        "mc_median_pblh_m": result.monte_carlo.median_m,
        "mc_std_m": result.monte_carlo.std_m,
        "mc_lower_percentile_m": result.monte_carlo.lower_percentile_m,
        "mc_upper_percentile_m": result.monte_carlo.upper_percentile_m,
    }

    candidates = result.candidates if include_unselected else [c for c in result.candidates if c.is_selected_pblh]
    rows = []
    for candidate in candidates:
        row = dict(shared)
        row.update(
            {
                "profile_offset": candidate.profile_offset,
                "profile_latitude": candidate.profile_latitude,
                "profile_longitude": candidate.profile_longitude,
                "profile_time": candidate.profile_time,
                "candidate_height_m": candidate.candidate_height_m,
                "profile_detected_heights_m": _format_height_list(candidate.detected_heights_m),
                "confirmed_by_gradient": candidate.confirmed_by_gradient,
                "consensus_score": candidate.consensus_score,
                "is_selected_pblh": candidate.is_selected_pblh,
            }
        )
        rows.append(row)
    return rows


def rejected_case_row(case_id: str, reference_lat: float, reference_lon: float, reason: str) -> dict:
    return {
        "case_id": case_id,
        "status": "rejected",
        "rejection_reason": reason,
        "reference_latitude": reference_lat,
        "reference_longitude": reference_lon,
    }


def run_batch(
    manifest: pd.DataFrame,
    config: HVGConfig,
    seed: int | None = None,
    figures_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Process every row of ``manifest`` and return the combined long-format
    results table (see :func:`case_result_to_rows`).

    ``manifest`` must have columns ``aebd_path``, ``reference_lat`` and
    ``reference_longitude``, plus the optional ``afm_path`` and ``case_id``.
    A rejected case contributes a single row with ``status="rejected"`` and a
    ``rejection_reason`` instead of raising. ``figures_dir`` is forwarded to
    :func:`process_overpass` (see ``config.output.save_summary_figures``).
    """
    rng = np.random.default_rng(seed if seed is not None else config.monte_carlo.random_seed)
    all_rows: list[dict] = []

    for row in manifest.itertuples(index=False):
        row = row._asdict() if hasattr(row, "_asdict") else dict(zip(manifest.columns, row))
        aebd_path = row["aebd_path"]
        afm_path = row.get("afm_path") or None
        reference_lat = float(row["reference_lat"])
        reference_lon = float(row["reference_lon"])
        case_id = row.get("case_id") or Path(aebd_path).stem

        try:
            result = process_overpass(
                aebd_path=aebd_path,
                afm_path=afm_path,
                reference_lat=reference_lat,
                reference_lon=reference_lon,
                config=config,
                case_id=case_id,
                rng=rng,
                figures_dir=figures_dir,
            )
            all_rows.extend(case_result_to_rows(result, include_unselected=config.output.include_unselected_candidates))
        except (CollocationError, CloudScreeningRejection, NoCandidateError) as exc:
            LOGGER.warning("case=%s rejected: %s", case_id, exc)
            all_rows.append(rejected_case_row(case_id, reference_lat, reference_lon, str(exc)))

    return pd.DataFrame(all_rows)


_LAT_LON_COLUMNS = (
    "reference_latitude",
    "reference_longitude",
    "selected_profile_latitude",
    "selected_profile_longitude",
    "profile_latitude",
    "profile_longitude",
)
_PBLH_COLUMNS = (
    "selected_pblh_m",
    "candidate_height_m",
    "mc_median_pblh_m",
    "mc_std_m",
    "mc_lower_percentile_m",
    "mc_upper_percentile_m",
)


def write_results(results: pd.DataFrame, output_path: str | Path, output_format: str = "csv") -> None:
    results = results.copy()
    for column in _LAT_LON_COLUMNS:
        if column in results.columns:
            results[column] = results[column].round(3)
    for column in _PBLH_COLUMNS:
        if column in results.columns:
            results[column] = results[column].round().astype("Int64")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_format == "csv":
        results.to_csv(output_path, index=False)
    elif output_format == "parquet":
        results.to_parquet(output_path, index=False)
    else:
        raise ValueError(f"Unsupported output format: {output_format}")
