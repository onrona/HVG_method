import numpy as np
import pytest

from hvg_method.detection import ProfileCandidate, detect_profile_candidate, rank_candidates


def _bump(heights: np.ndarray, center: float, amplitude: float, width: float) -> np.ndarray:
    return amplitude * np.exp(-0.5 * ((heights - center) / width) ** 2)


HEIGHTS = np.linspace(0.0, 4000.0, 81)
# A tiny monotonic slope on the baseline keeps it strictly increasing away
# from the lower edge, so the boundary-extension rule in
# detect_profile_candidate (meant for a genuine edge maximum) is not
# spuriously triggered by two numerically-tied flat samples near the floor.
_BASELINE = 0.05 + 1e-5 * (HEIGHTS / HEIGHTS.max())


def test_prefers_lowest_confirmed_maximum():
    variance = _BASELINE + _bump(HEIGHTS, 1000.0, 0.8, 80.0) + _bump(HEIGHTS, 3000.0, 0.6, 80.0)
    gradient = _bump(HEIGHTS, 1000.0, 0.8, 80.0)  # only the 1000 m peak is confirmed

    candidate = detect_profile_candidate(
        variance, gradient, HEIGHTS, min_height_m=200.0, max_height_m=4500.0, gradient_threshold=0.1
    )
    assert candidate is not None
    assert candidate.confirmed_by_gradient
    assert abs(candidate.height_m - 1000.0) < 60.0


def test_falls_back_to_lowest_unconfirmed_maximum():
    variance = _BASELINE + _bump(HEIGHTS, 1000.0, 0.8, 80.0) + _bump(HEIGHTS, 3000.0, 0.9, 80.0)
    gradient = np.zeros_like(HEIGHTS)  # nothing confirmed

    candidate = detect_profile_candidate(
        variance, gradient, HEIGHTS, min_height_m=200.0, max_height_m=4500.0, gradient_threshold=0.1
    )
    assert candidate is not None
    assert not candidate.confirmed_by_gradient
    assert abs(candidate.height_m - 1000.0) < 60.0


def test_returns_none_when_search_range_has_no_data():
    variance = _BASELINE + _bump(HEIGHTS, 1000.0, 0.8, 80.0)
    gradient = _bump(HEIGHTS, 1000.0, 0.8, 80.0)
    # HEIGHTS tops out at 4000 m, so [5000, 6000] contains no sample at all.
    candidate = detect_profile_candidate(
        variance, gradient, HEIGHTS, min_height_m=5000.0, max_height_m=6000.0, gradient_threshold=0.1
    )
    assert candidate is None


def test_consensus_prefers_majority_over_center_offset():
    candidates = [
        ProfileCandidate(profile_offset=-2, height_m=1000.0, confirmed_by_gradient=True),
        ProfileCandidate(profile_offset=-1, height_m=1010.0, confirmed_by_gradient=True),
        ProfileCandidate(profile_offset=0, height_m=1500.0, confirmed_by_gradient=True),  # minority, at the center
        ProfileCandidate(profile_offset=1, height_m=1005.0, confirmed_by_gradient=True),
        ProfileCandidate(profile_offset=2, height_m=995.0, confirmed_by_gradient=True),
    ]
    n_levels, n_columns = 10, 5
    variance_matrix = np.full((n_levels, n_columns), 0.5)
    gradient_matrix = np.full((n_levels, n_columns), 0.5)
    height_matrix = np.tile(np.linspace(0, 2000, n_levels), (n_columns, 1)).T

    ranked = rank_candidates(
        candidates,
        tolerance_m=206.0,
        variance_matrix=variance_matrix,
        gradient_matrix=gradient_matrix,
        height_matrix=height_matrix,
        center_index=2,
    )
    selected = next(c for c in ranked if c.is_selected)
    assert abs(selected.height_m - 1000.0) < 20.0
    assert selected.consensus_score == 4


def test_consensus_breaks_ties_by_proximity_to_center():
    candidates = [
        ProfileCandidate(profile_offset=-2, height_m=1000.0, confirmed_by_gradient=True),
        ProfileCandidate(profile_offset=-1, height_m=1005.0, confirmed_by_gradient=True),
        ProfileCandidate(profile_offset=1, height_m=2000.0, confirmed_by_gradient=True),
        ProfileCandidate(profile_offset=2, height_m=2005.0, confirmed_by_gradient=True),
    ]
    n_levels, n_columns = 10, 5
    variance_matrix = np.full((n_levels, n_columns), 0.5)
    gradient_matrix = np.full((n_levels, n_columns), 0.5)
    height_matrix = np.tile(np.linspace(0, 3000, n_levels), (n_columns, 1)).T

    ranked = rank_candidates(
        candidates,
        tolerance_m=206.0,
        variance_matrix=variance_matrix,
        gradient_matrix=gradient_matrix,
        height_matrix=height_matrix,
        center_index=2,
    )
    selected = next(c for c in ranked if c.is_selected)
    # Both groups have a consensus score of 2; the lower-|offset| group (-1) wins.
    assert selected.profile_offset == -1
