"""Per-profile PBLH candidate detection and the multi-profile consensus vote
that picks the representative PBLH for an overpass (manuscript Sect. 3.4.3).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import find_peaks


@dataclass
class ProfileCandidate:
    """The candidate PBLH height produced by one profile (``height_m``, used
    in the cross-profile consensus vote), plus every layer height the
    variance-gradient diagnostic detected in that same profile
    (``detected_heights_m``, ascending), ``height_m`` included.
    """

    profile_offset: int
    height_m: float
    confirmed_by_gradient: bool
    detected_heights_m: list[float] = field(default_factory=list)


@dataclass
class ConsensusCandidate:
    """A profile's candidate, scored and ranked against the others."""

    profile_offset: int
    height_m: float
    confirmed_by_gradient: bool
    consensus_score: int
    is_selected: bool
    detected_heights_m: list[float] = field(default_factory=list)


def detect_profile_candidate(
    variance_1d: np.ndarray,
    gradient_1d: np.ndarray,
    heights_1d: np.ndarray,
    min_height_m: float,
    max_height_m: float,
    gradient_threshold: float,
) -> ProfileCandidate | None:
    """Candidate PBLH height for a single profile.

    Local maxima of the normalized variance are found first (``find_peaks``,
    including flat plateaus, plus the two range edges when they are
    themselves non-increasing away from the boundary). A maximum is
    "confirmed" when the transformed gradient exceeds ``gradient_threshold``
    at the same bin or either neighbour. The search proceeds upward from the
    surface; the lowest confirmed maximum is returned, or -- if none is
    confirmed -- the lowest maximum of either kind.
    """
    variance_1d = np.asarray(variance_1d, dtype=float)
    gradient_1d = np.asarray(gradient_1d, dtype=float)
    heights_1d = np.asarray(heights_1d, dtype=float)

    mask = (
        (heights_1d >= min_height_m)
        & (heights_1d <= max_height_m)
        & np.isfinite(variance_1d)
        & np.isfinite(gradient_1d)
    )
    if not np.any(mask):
        return None

    variance = variance_1d[mask]
    gradient = gradient_1d[mask]
    heights = heights_1d[mask]

    maxima = find_peaks(variance, plateau_size=True)[0].astype(int).tolist()
    if len(variance) > 1:
        if variance[0] >= variance[1]:
            maxima.insert(0, 0)
        if variance[-1] >= variance[-2]:
            maxima.append(len(variance) - 1)
    if not maxima:
        maxima = [int(np.nanargmax(variance))]
    maxima = sorted(set(maxima), key=lambda i: heights[i])

    confirmed = [
        i
        for i in maxima
        if any(gradient[j] > gradient_threshold for j in range(max(0, i - 1), min(len(gradient), i + 2)))
    ]

    is_confirmed = len(confirmed) > 0
    selected = confirmed[0] if is_confirmed else maxima[0]

    return ProfileCandidate(
        profile_offset=0,  # filled in by the caller, which knows the offset
        height_m=float(heights[selected]),
        confirmed_by_gradient=is_confirmed,
        detected_heights_m=[float(heights[i]) for i in maxima],
    )


def detect_candidates(
    variance_matrix: np.ndarray,
    gradient_matrix: np.ndarray,
    height_matrix: np.ndarray,
    center_index: int,
    offsets: tuple[int, ...],
    min_height_m: float,
    max_height_m: float,
    gradient_threshold: float,
) -> list[ProfileCandidate]:
    """One :class:`ProfileCandidate` per offset in ``offsets`` that falls
    inside the available matrix, relative to ``center_index``.
    """
    n_profiles = variance_matrix.shape[1]
    candidates = []
    for offset in offsets:
        column = center_index + offset
        if column < 0 or column >= n_profiles:
            continue
        candidate = detect_profile_candidate(
            variance_matrix[:, column],
            gradient_matrix[:, column],
            height_matrix[:, column],
            min_height_m=min_height_m,
            max_height_m=max_height_m,
            gradient_threshold=gradient_threshold,
        )
        if candidate is not None:
            candidates.append(
                ProfileCandidate(
                    profile_offset=offset,
                    height_m=candidate.height_m,
                    confirmed_by_gradient=candidate.confirmed_by_gradient,
                    detected_heights_m=candidate.detected_heights_m,
                )
            )
    return candidates


def rank_candidates(
    candidates: list[ProfileCandidate],
    tolerance_m: float,
    variance_matrix: np.ndarray,
    gradient_matrix: np.ndarray,
    height_matrix: np.ndarray,
    center_index: int,
) -> list[ConsensusCandidate]:
    """Score and rank candidates by consensus, then return them best-first.

    Ranking (Sect. 3.4.3): (i) highest consensus score -- how many of the
    other candidates fall within ``tolerance_m`` of this one's height; (ii)
    for confirmed candidates, the smallest mean |variance - gradient| gap
    within +/-1 bin of the candidate; (iii) confirmed over unconfirmed;
    (iv) closest to the central profile; (v) lowest height.
    """
    heights = np.array([c.height_m for c in candidates], dtype=float)
    annotated = []
    for candidate, height in zip(candidates, heights):
        score = int(np.sum(np.abs(heights - height) <= tolerance_m))

        column = center_index + candidate.profile_offset
        column_heights = height_matrix[:, column]
        bin_index = int(np.argmin(np.abs(column_heights - height)))
        lo, hi = max(0, bin_index - 1), min(variance_matrix.shape[0], bin_index + 2)
        var_local = variance_matrix[lo:hi, column]
        grad_local = gradient_matrix[lo:hi, column]
        valid = np.isfinite(var_local) & np.isfinite(grad_local)
        gap = float(np.nanmean(np.abs(var_local[valid] - grad_local[valid]))) if np.any(valid) else np.inf

        annotated.append((candidate, score, gap))

    ranked = sorted(
        annotated,
        key=lambda item: (
            -item[1],
            item[2] if item[0].confirmed_by_gradient else np.inf,
            -int(item[0].confirmed_by_gradient),
            abs(item[0].profile_offset),
            item[0].height_m,
        ),
    )
    return [
        ConsensusCandidate(
            profile_offset=candidate.profile_offset,
            height_m=candidate.height_m,
            confirmed_by_gradient=candidate.confirmed_by_gradient,
            consensus_score=score,
            is_selected=(rank == 0),
            detected_heights_m=candidate.detected_heights_m,
        )
        for rank, (candidate, score, _gap) in enumerate(ranked)
    ]
