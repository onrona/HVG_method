import numpy as np
import pytest

from hvg_method.diffusion import adaptive_kappa
from hvg_method.montecarlo import run_monte_carlo


def _build_matrix(step_profile, n_profiles=5):
    heights, backscatter, _true_pblh = step_profile
    matrix = np.tile(backscatter[:, np.newaxis], (1, n_profiles))
    height_matrix = np.tile(heights[:, np.newaxis], (1, n_profiles))
    return matrix, height_matrix


def _run(matrix, height_matrix, uncertainty, seed):
    kappa = adaptive_kappa(matrix, percentile=90.0)
    return run_monte_carlo(
        raw_backscatter=matrix,
        uncertainty=uncertainty,
        height_matrix=height_matrix,
        representative_column=matrix.shape[1] // 2,
        kappa=kappa,
        n_simulations=10,
        diffusion_n_iterations=10,
        diffusion_step_size=0.22,
        diffusion_edge_stopping_function="rational",
        variance_window_bins=3,
        min_height_m=200.0,
        max_height_m=4500.0,
        gradient_threshold=0.1,
        percentiles=(16.0, 84.0),
        rng=np.random.default_rng(seed),
    )


def test_zero_uncertainty_gives_reproducible_result(step_profile):
    matrix, height_matrix = _build_matrix(step_profile)
    result = _run(matrix, height_matrix, np.zeros_like(matrix), seed=0)

    assert result.n_valid == result.n_requested
    assert result.std_m == pytest.approx(0.0, abs=1e-6)
    assert np.isfinite(result.median_m)


def test_same_seed_gives_identical_result(step_profile):
    matrix, height_matrix = _build_matrix(step_profile)
    uncertainty = 0.05 * matrix

    result_a = _run(matrix, height_matrix, uncertainty, seed=42)
    result_b = _run(matrix, height_matrix, uncertainty, seed=42)

    assert result_a.median_m == result_b.median_m
    np.testing.assert_array_equal(result_a.pblh_values_m, result_b.pblh_values_m)


def test_nan_uncertainty_is_treated_as_unperturbed(step_profile):
    matrix, height_matrix = _build_matrix(step_profile)
    uncertainty = np.full_like(matrix, np.nan)
    result = _run(matrix, height_matrix, uncertainty, seed=0)

    assert result.std_m == pytest.approx(0.0, abs=1e-6)


def test_uncertainty_percentiles_bracket_the_median(step_profile):
    matrix, height_matrix = _build_matrix(step_profile)
    uncertainty = 0.2 * matrix
    result = _run(matrix, height_matrix, uncertainty, seed=1)

    assert result.lower_percentile_m <= result.median_m <= result.upper_percentile_m
