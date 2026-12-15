import numpy as np
import pytest

from hvg_method.detection import detect_profile_candidate
from hvg_method.diagnostics import compute_normalized_var_grad, local_variance, robust_normalize


def test_robust_normalize_bounds():
    values = np.array([-100.0, 0.0, 1.0, 2.0, 3.0, 1000.0])
    normalized = robust_normalize(values)
    assert normalized.min() >= 0.0
    assert normalized.max() <= 1.0


def test_local_variance_shape_and_edge_nans():
    data = np.random.default_rng(0).normal(size=(21, 4))
    variance = local_variance(data, window_bins=3)
    assert variance.shape == data.shape
    assert np.isnan(variance[0]).all()
    assert np.isnan(variance[-1]).all()
    assert np.isfinite(variance[10]).all()


def test_local_variance_rejects_oversized_window():
    data = np.zeros((5, 2))
    with pytest.raises(ValueError):
        local_variance(data, window_bins=6)


def test_local_variance_zero_for_constant_column():
    data = np.ones((10, 1)) * 5.0
    variance = local_variance(data, window_bins=3)
    assert np.nanmax(variance) == pytest.approx(0.0)


def test_variance_and_gradient_peak_near_step(step_profile):
    heights, backscatter, true_pblh = step_profile
    matrix = backscatter[:, np.newaxis]
    height_matrix = heights[:, np.newaxis]

    variance_norm, gradient_norm = compute_normalized_var_grad(matrix, height_matrix, variance_window_bins=3)

    assert variance_norm.shape == matrix.shape
    assert gradient_norm.shape == matrix.shape
    assert np.nanmin(variance_norm) >= 0.0 and np.nanmax(variance_norm) <= 1.0
    assert np.nanmin(gradient_norm) >= 0.0 and np.nanmax(gradient_norm) <= 1.0

    # Go through the real detection step (not a bare argmax): percentile
    # clipping can create a tied plateau around the true transition, and
    # find_peaks (not argmax) is what correctly resolves its centre.
    candidate = detect_profile_candidate(
        variance_norm[:, 0], gradient_norm[:, 0], heights,
        min_height_m=200.0, max_height_m=4500.0, gradient_threshold=0.1,
    )
    assert candidate is not None
    assert candidate.confirmed_by_gradient
    assert abs(candidate.height_m - true_pblh) < 100.0
