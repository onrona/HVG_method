"""Variance and gradient diagnostics computed from the diffusion-smoothed
backscatter matrix (manuscript Sect. 3.4.2-3.4.3).
"""
from __future__ import annotations

import numpy as np


def robust_normalize(values: np.ndarray) -> np.ndarray:
    """Min-max scaling to [0, 1] using the 5th/95th percentiles (Eq. 4)."""
    p5, p95 = np.nanpercentile(values, [5, 95])
    return np.clip((values - p5) / (p95 - p5 + 1e-20), 0, 1)


def local_variance(matrix: np.ndarray, window_bins: int) -> np.ndarray:
    """Sample variance in a centred sliding window along axis 0 (height).

    Returns an array with the same shape as ``matrix``; bins too close to the
    top/bottom edge to hold a full window are NaN.
    """
    n_rows, n_cols = matrix.shape
    if window_bins > n_rows:
        raise ValueError("window_bins cannot exceed the number of height bins")

    windows = np.lib.stride_tricks.sliding_window_view(matrix, window_shape=window_bins, axis=0)
    variance = np.var(windows, axis=-1, ddof=1)

    expanded = np.full((n_rows, n_cols), np.nan)
    offset = (window_bins - 1) // 2
    expanded[offset : offset + variance.shape[0], :] = variance
    return expanded


def compute_normalized_var_grad(
    smoothed_matrix: np.ndarray,
    height_matrix: np.ndarray,
    variance_window_bins: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalized local-variance and transformed log-gradient diagnostics.

    The log-gradient is negated and clipped at zero so that the backscatter
    decreases with height typical of the PBL top become positive peaks,
    directly comparable to the variance maxima (Sect. 3.4.3).
    """
    variance = local_variance(smoothed_matrix, window_bins=variance_window_bins)
    log_backscatter = np.log(smoothed_matrix + 1e-15)

    gradient = np.zeros_like(log_backscatter)
    n_profiles = log_backscatter.shape[1]
    for col in range(n_profiles):
        gradient[:, col] = np.gradient(log_backscatter[:, col], height_matrix[:, col])

    decreasing_gradient = np.where(-gradient > 0, -gradient, 0.0)

    return robust_normalize(variance), robust_normalize(decreasing_gradient)
