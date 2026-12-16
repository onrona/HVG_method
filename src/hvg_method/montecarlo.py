"""Monte Carlo propagation of A-EBD measurement noise into the retrieved
PBLH, at the representative profile chosen by the consensus vote
(manuscript Sect. 3.4.4).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .detection import detect_profile_candidate
from .diagnostics import compute_normalized_var_grad
from .diffusion import anisotropic_diffusion


@dataclass
class MonteCarloResult:
    n_requested: int
    n_valid: int
    pblh_values_m: np.ndarray
    median_m: float
    std_m: float
    lower_percentile_m: float
    upper_percentile_m: float
    # One row per realization: that realization's own diffusion-smoothed backscatter profile at
    # ``representative_column`` (n_simulations, n_levels) -- kept for the Monte Carlo summary
    # figure (see visualization.py), which needs more than the final per-realization PBLH.
    noisy_profiles_m: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))


def run_monte_carlo(
    raw_backscatter: np.ndarray,
    uncertainty: np.ndarray,
    height_matrix: np.ndarray,
    representative_column: int,
    kappa: float,
    n_simulations: int,
    diffusion_n_iterations: int,
    diffusion_step_size: float,
    diffusion_edge_stopping_function: str,
    variance_window_bins: int,
    min_height_m: float,
    max_height_m: float,
    gradient_threshold: float,
    percentiles: tuple[float, float],
    rng: np.random.Generator,
) -> MonteCarloResult:
    """Perturb the whole backscatter matrix ``n_simulations`` times with
    Gaussian noise drawn from ``uncertainty`` (pixels without an uncertainty
    estimate, i.e. non-finite entries, are left unperturbed), re-run the
    filtering and diagnostics each time, and re-detect the PBLH at the fixed
    ``representative_column``. ``kappa`` is computed once from the original,
    noise-free matrix and kept fixed across realizations, so the spread
    reflects noise propagation rather than filter-setting variation.
    """
    effective_sigma = np.where(np.isfinite(uncertainty), uncertainty, 0.0)
    heights_at_representative = height_matrix[:, representative_column]

    pblh_values = []
    noisy_profiles = []
    for _ in range(n_simulations):
        noise = rng.normal(loc=0.0, scale=effective_sigma)
        noisy_backscatter = np.clip(raw_backscatter + noise, 0.0, None)

        smoothed = anisotropic_diffusion(
            noisy_backscatter,
            n_iterations=diffusion_n_iterations,
            kappa=kappa,
            step_size=diffusion_step_size,
            edge_stopping_function=diffusion_edge_stopping_function,
        )
        noisy_profiles.append(smoothed[:, representative_column])
        variance_norm, gradient_norm = compute_normalized_var_grad(
            smoothed, height_matrix, variance_window_bins=variance_window_bins
        )
        candidate = detect_profile_candidate(
            variance_norm[:, representative_column],
            gradient_norm[:, representative_column],
            heights_at_representative,
            min_height_m=min_height_m,
            max_height_m=max_height_m,
            gradient_threshold=gradient_threshold,
        )
        if candidate is not None:
            pblh_values.append(candidate.height_m)

    noisy_profiles_m = np.array(noisy_profiles, dtype=float)
    values = np.array(pblh_values, dtype=float)
    if values.size == 0:
        return MonteCarloResult(
            n_requested=n_simulations,
            n_valid=0,
            pblh_values_m=values,
            median_m=float("nan"),
            std_m=float("nan"),
            lower_percentile_m=float("nan"),
            upper_percentile_m=float("nan"),
            noisy_profiles_m=noisy_profiles_m,
        )

    lower, upper = percentiles
    return MonteCarloResult(
        n_requested=n_simulations,
        n_valid=int(values.size),
        pblh_values_m=values,
        median_m=float(np.median(values)),
        std_m=float(np.std(values)),
        lower_percentile_m=float(np.percentile(values, lower)),
        upper_percentile_m=float(np.percentile(values, upper)),
        noisy_profiles_m=noisy_profiles_m,
    )
