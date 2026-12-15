import numpy as np
import pytest

from hvg_method.diffusion import adaptive_kappa, anisotropic_diffusion


def test_rejects_unstable_step_size():
    matrix = np.ones((10, 10))
    with pytest.raises(ValueError):
        anisotropic_diffusion(matrix, n_iterations=5, kappa=1.0, step_size=0.3)


def test_rejects_unknown_edge_stopping_function():
    matrix = np.ones((10, 10))
    with pytest.raises(ValueError):
        anisotropic_diffusion(matrix, n_iterations=5, kappa=1.0, step_size=0.2, edge_stopping_function="nope")


def test_smooths_flat_noisy_region():
    rng = np.random.default_rng(0)
    flat = np.full((40, 20), 1.0) + rng.normal(0, 0.05, size=(40, 20))
    smoothed = anisotropic_diffusion(flat, n_iterations=20, kappa=0.05, step_size=0.22)
    assert smoothed.std() < flat.std()


def test_preserves_sharp_edge():
    step = np.zeros((60, 10))
    step[:30, :] = 1.0  # sharp transition at row 30
    kappa = adaptive_kappa(step, percentile=90.0)
    smoothed = anisotropic_diffusion(step, n_iterations=20, kappa=kappa, step_size=0.22)
    # The edge should still be much sharper than a fully blurred profile.
    edge_jump = abs(smoothed[29, 5] - smoothed[30, 5])
    assert edge_jump > 0.3


def test_adaptive_kappa_handles_all_nan():
    matrix = np.full((5, 5), np.nan)
    assert adaptive_kappa(matrix) > 0


def test_adaptive_kappa_scales_with_gradient_magnitude():
    small = np.tile(np.linspace(0, 1, 20), (5, 1)).T
    large = np.tile(np.linspace(0, 100, 20), (5, 1)).T
    assert adaptive_kappa(large) > adaptive_kappa(small)
