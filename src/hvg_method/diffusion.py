"""2D anisotropic (Perona-Malik) diffusion used to denoise the along-track
attenuated-backscatter matrix ahead of the variance/gradient diagnostics
(manuscript Sect. 3.4.2).
"""
from __future__ import annotations

import numpy as np


def anisotropic_diffusion(
    matrix: np.ndarray,
    n_iterations: int,
    kappa: float,
    step_size: float,
    edge_stopping_function: str = "rational",
) -> np.ndarray:
    """Edge-preserving smoothing: strong within homogeneous regions, inhibited
    across gradients larger than ``kappa``.

    Boundaries are replicated (Neumann / zero-gradient), not periodic: the
    height axis (surface vs. profile top) and the along-track axis (the two
    ends of the along-track window) are not physically adjacent, so wrapping
    them together would leak signal between unrelated regions.

    Parameters
    ----------
    matrix : along-track backscatter matrix (height x profile).
    n_iterations : number of diffusion steps.
    kappa : gradient-magnitude threshold (see :func:`adaptive_kappa`).
    step_size : must be <= 0.25 for numerical stability.
    edge_stopping_function : 'rational' (default) or 'exponential'.
    """
    if step_size > 0.25:
        raise ValueError("step_size must be <= 0.25 for numerical stability")
    if edge_stopping_function not in ("rational", "exponential"):
        raise ValueError("edge_stopping_function must be 'rational' or 'exponential'")

    def conductance(gradient: np.ndarray) -> np.ndarray:
        if edge_stopping_function == "exponential":
            return np.exp(-((gradient / kappa) ** 2))
        return 1.0 / (1.0 + (gradient / kappa) ** 2)

    field = np.array(matrix, dtype=float, copy=True)
    for _ in range(n_iterations):
        padded = np.pad(field, 1, mode="edge")
        grad_down = padded[2:, 1:-1] - field
        grad_up = padded[:-2, 1:-1] - field
        grad_right = padded[1:-1, 2:] - field
        grad_left = padded[1:-1, :-2] - field

        field += step_size * (
            conductance(grad_down) * grad_down
            + conductance(grad_up) * grad_up
            + conductance(grad_right) * grad_right
            + conductance(grad_left) * grad_left
        )
    return field


def adaptive_kappa(matrix: np.ndarray, percentile: float = 90.0, axis: int = 0, min_kappa: float = 1e-12) -> float:
    """Edge-stopping threshold scaled to this overpass's own backscatter range.

    kappa is set from a high percentile of the matrix's own vertical-gradient
    magnitude (``axis=0``, the height axis), not the along-track one: the PBL
    top is a sharp transition in the height direction that must be preserved,
    while neighbouring profiles within the along-track window are expected to
    vary smoothly. Calibrating on the vertical gradient keeps genuine PBL-top
    steps above threshold (preserved) while along-track gradients mostly fall
    below it (smoothed).
    """
    gradient = np.diff(np.asarray(matrix, dtype=float), axis=axis)
    finite_gradient = np.abs(gradient[np.isfinite(gradient)])
    if finite_gradient.size == 0:
        return min_kappa
    kappa = float(np.nanpercentile(finite_gradient, percentile))
    if not np.isfinite(kappa) or kappa <= 0:
        return min_kappa
    return kappa
