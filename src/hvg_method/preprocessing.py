"""Along-track window extraction, quality control, cloud screening and gap
filling applied to A-EBD/A-FM data before the HVG retrieval itself
(manuscript Sect. 3.1 and 3.4.1).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, replace

import numpy as np

from .config import CloudScreeningConfig, DataConfig
from .geo import closest_profile_index
from .io_earthcare import AEBDData, AFMData


class CollocationError(Exception):
    """Raised when no ATLID profile falls within the collocation radius."""


class CloudScreeningRejection(Exception):
    """Raised when too many profiles in the window are cloud-contaminated."""


@dataclass
class OverpassWindow:
    """Along-track window centred on the reference point, ready for the HVG
    filtering/detection stages. 2D arrays are (n_levels, n_profiles).
    """

    height_agl_m: np.ndarray
    backscatter: np.ndarray
    uncertainty: np.ndarray
    latitude: np.ndarray  # (n_profiles,)
    longitude: np.ndarray  # (n_profiles,)
    time: np.ndarray  # (n_profiles,) datetime.datetime
    surface_elevation_m: np.ndarray  # (n_profiles,)
    center_index: int  # column of the profile closest to the reference point
    distance_to_reference_km: float
    orbit_frame: str | None
    idx_start: int  # global AEBD/AFM profile index this window starts at
    idx_end: int  # exclusive global end index
    n_profiles_discarded_by_cloud: int = 0


def extract_window(aebd: AEBDData, reference_lat: float, reference_lon: float, config: DataConfig) -> OverpassWindow:
    center_global, distance_km = closest_profile_index(reference_lat, reference_lon, aebd.latitude, aebd.longitude)
    if distance_km > config.collocation_radius_km:
        raise CollocationError(
            f"Closest ATLID profile is {distance_km:.1f} km from the reference point, "
            f"outside the {config.collocation_radius_km:.0f} km collocation radius."
        )

    n_profiles_total = aebd.latitude.shape[0]
    half_width = config.half_width_profiles
    idx_start = max(center_global - half_width, 0)
    idx_end = min(center_global + half_width + 1, n_profiles_total)
    center_local = center_global - idx_start

    height_asl = aebd.height_asl_m[idx_start:idx_end, :]
    elevation = aebd.elevation_m[idx_start:idx_end]
    backscatter = aebd.backscatter[idx_start:idx_end, :].astype(float)
    uncertainty = aebd.backscatter_uncertainty[idx_start:idx_end, :].astype(float)
    height_agl = height_asl - elevation[:, np.newaxis]

    height_mask = (height_agl[center_local] >= 0) & (height_agl[center_local] <= config.max_analysis_height_m)
    height_agl = height_agl[:, height_mask]
    backscatter = backscatter[:, height_mask]
    uncertainty = uncertainty[:, height_mask]

    uncertainty_is_sentinel = ~np.isfinite(uncertainty) | (np.abs(uncertainty) > config.error_sentinel_threshold_m)
    invalid = (
        (backscatter <= config.min_valid_backscatter)
        | (backscatter >= config.max_valid_backscatter)
        | uncertainty_is_sentinel
    )
    backscatter[invalid] = np.nan
    uncertainty[invalid] = np.nan

    return OverpassWindow(
        height_agl_m=height_agl.T,
        backscatter=backscatter.T,
        uncertainty=uncertainty.T,
        latitude=aebd.latitude[idx_start:idx_end],
        longitude=aebd.longitude[idx_start:idx_end],
        time=aebd.time[idx_start:idx_end],
        surface_elevation_m=elevation,
        center_index=center_local,
        distance_to_reference_km=distance_km,
        orbit_frame=aebd.orbit_frame,
        idx_start=idx_start,
        idx_end=idx_end,
    )


def _cloud_fraction_per_profile(afm: AFMData, idx_start: int, idx_end: int, height_limit_m: float) -> np.ndarray:
    height_agl = afm.height_asl_m[idx_start:idx_end, :] - afm.elevation_m[idx_start:idx_end, np.newaxis]
    valid = (height_agl > 0) & (height_agl < height_limit_m)
    featuremask = afm.featuremask[idx_start:idx_end, :]

    is_cloud_or_attenuated = np.isin(featuremask, (-1, 10)) & valid
    total_valid = valid.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        fraction_pct = np.where(total_valid > 0, is_cloud_or_attenuated.sum(axis=1) / total_valid * 100.0, 100.0)
    return fraction_pct


def apply_cloud_screening(window: OverpassWindow, afm: AFMData, config: CloudScreeningConfig) -> OverpassWindow:
    """Mask cloud-contaminated profiles using the A-FM feature mask.

    A profile is discarded (its backscatter/uncertainty set to NaN) when its
    own cloud/attenuated-signal fraction, or that of either along-track
    neighbour, reaches ``cloud_fraction_threshold_pct``. The whole overpass
    is rejected (:class:`CloudScreeningRejection`) if more than
    ``max_discarded_fraction_pct`` of the window ends up discarded
    (Sect. 3.4.1).

    A-FM is assumed to share A-EBD's Joint Standard Grid, so the same global
    profile indices (``window.idx_start``/``idx_end``) are reused directly.
    """
    if not config.enabled:
        return window

    n_afm_profiles = afm.featuremask.shape[0]
    if window.idx_end > n_afm_profiles:
        warnings.warn(
            "A-FM has fewer profiles than A-EBD; the window will be clipped to A-FM's extent.",
            stacklevel=2,
        )

    idx_end = min(window.idx_end, n_afm_profiles)
    fraction_pct = _cloud_fraction_per_profile(afm, window.idx_start, idx_end, config.cloud_height_limit_m)

    too_cloudy = fraction_pct >= config.cloud_fraction_threshold_pct
    discard = too_cloudy.copy()
    discard[1:] |= too_cloudy[:-1]
    discard[:-1] |= too_cloudy[1:]

    n_window_profiles = window.backscatter.shape[1]
    discard = np.pad(discard, (0, n_window_profiles - discard.size), constant_values=True)

    discarded_fraction_pct = 100.0 * discard.sum() / n_window_profiles
    if discarded_fraction_pct > config.max_discarded_fraction_pct:
        raise CloudScreeningRejection(
            f"{discarded_fraction_pct:.1f}% of the window is cloud-contaminated, "
            f"above the {config.max_discarded_fraction_pct:.0f}% rejection threshold."
        )

    backscatter = window.backscatter.copy()
    uncertainty = window.uncertainty.copy()
    backscatter[:, discard] = np.nan
    uncertainty[:, discard] = np.nan

    return replace(
        window,
        backscatter=backscatter,
        uncertainty=uncertainty,
        n_profiles_discarded_by_cloud=int(discard.sum()),
    )


def fill_gaps_and_prune(window: OverpassWindow, config: DataConfig) -> OverpassWindow:
    """Log-linear-interpolate small gaps, drop profiles left entirely
    invalid, and zero-fill whatever gaps remain (the diffusion filter has no
    native NaN handling).

    Raises :class:`CollocationError` if the reference profile itself ends up
    entirely invalid.
    """
    backscatter = window.backscatter.copy()
    uncertainty = window.uncertainty.copy()
    n_levels, n_profiles = backscatter.shape

    for col in range(n_profiles):
        profile = backscatter[:, col]
        valid = np.isfinite(profile)
        if valid.all() or not valid.any():
            continue
        if valid.sum() / n_levels < config.min_valid_fraction_for_interp:
            continue

        bins = np.arange(n_levels)
        gaps = np.where(~valid)[0]
        log_profile = np.log(profile[valid])
        log_uncertainty = np.log(uncertainty[valid, col])
        backscatter[gaps, col] = np.exp(np.interp(gaps, bins[valid], log_profile))
        uncertainty[gaps, col] = np.exp(np.interp(gaps, bins[valid], log_uncertainty))

    fully_invalid = ~np.isfinite(backscatter).any(axis=0)
    if fully_invalid[window.center_index]:
        raise CollocationError("The reference profile is entirely invalid after quality control.")

    keep = ~fully_invalid
    new_center_index = int(np.cumsum(keep)[window.center_index] - 1)

    backscatter = np.nan_to_num(backscatter[:, keep], nan=0.0)
    uncertainty = uncertainty[:, keep]

    return replace(
        window,
        backscatter=backscatter,
        uncertainty=uncertainty,
        height_agl_m=window.height_agl_m[:, keep],
        latitude=window.latitude[keep],
        longitude=window.longitude[keep],
        time=window.time[keep],
        surface_elevation_m=window.surface_elevation_m[keep],
        center_index=new_center_index,
    )
