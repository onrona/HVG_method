import datetime as dt

import numpy as np
import pytest

from hvg_method.config import CloudScreeningConfig, DataConfig
from hvg_method.io_earthcare import AEBDData, AFMData
from hvg_method.preprocessing import (
    CloudScreeningRejection,
    CollocationError,
    apply_cloud_screening,
    extract_window,
    fill_gaps_and_prune,
)


def _make_aebd(n_profiles=21, n_levels=40, lat0=50.0, lon0=5.0):
    latitude = lat0 + (np.arange(n_profiles) - n_profiles // 2) * 0.01
    longitude = np.full(n_profiles, lon0)
    elevation = np.zeros(n_profiles)
    height_agl = np.linspace(0, 6000, n_levels)
    height_asl = np.tile(height_agl, (n_profiles, 1))
    backscatter = np.full((n_profiles, n_levels), 1.0e-7)
    uncertainty = np.full((n_profiles, n_levels), 1.0e-8)
    time = np.array([dt.datetime(2025, 1, 1) + dt.timedelta(seconds=i) for i in range(n_profiles)])
    return AEBDData(
        path="synthetic.h5",
        orbit_frame="0001A",
        sensing_start=dt.datetime(2025, 1, 1),
        latitude=latitude,
        longitude=longitude,
        elevation_m=elevation,
        height_asl_m=height_asl,
        time=time,
        backscatter=backscatter,
        backscatter_uncertainty=uncertainty,
    )


def _make_afm(n_profiles=21, n_levels=40, cloudy_columns=()):
    elevation = np.zeros(n_profiles)
    height_asl = np.tile(np.linspace(0, 6000, n_levels), (n_profiles, 1))
    featuremask = np.zeros((n_profiles, n_levels), dtype=int)
    for col in cloudy_columns:
        featuremask[col, :] = 10  # thick cloud
    return AFMData(featuremask=featuremask, height_asl_m=height_asl, elevation_m=elevation)


def test_extract_window_centers_on_closest_profile():
    aebd = _make_aebd()
    config = DataConfig(half_width_profiles=5)
    window = extract_window(aebd, reference_lat=50.0, reference_lon=5.0, config=config)

    assert window.backscatter.shape[1] == 11  # 5 each side + center
    assert window.distance_to_reference_km < 0.1


def test_extract_window_rejects_far_reference_point():
    aebd = _make_aebd()
    config = DataConfig(collocation_radius_km=20.0)
    with pytest.raises(CollocationError):
        extract_window(aebd, reference_lat=60.0, reference_lon=5.0, config=config)


def test_cloud_screening_masks_contaminated_and_neighbouring_profiles():
    aebd = _make_aebd(n_profiles=21)
    afm = _make_afm(n_profiles=21, cloudy_columns=(10,))  # the central profile itself
    config = DataConfig(half_width_profiles=5)
    window = extract_window(aebd, reference_lat=50.0, reference_lon=5.0, config=config)

    screened = apply_cloud_screening(window, afm, CloudScreeningConfig())
    assert np.isnan(screened.backscatter[:, screened.center_index]).all()
    assert screened.n_profiles_discarded_by_cloud >= 1


def test_cloud_screening_rejects_overcast_overpass():
    aebd = _make_aebd(n_profiles=21)
    afm = _make_afm(n_profiles=21, cloudy_columns=range(21))
    config = DataConfig(half_width_profiles=5)
    window = extract_window(aebd, reference_lat=50.0, reference_lon=5.0, config=config)

    with pytest.raises(CloudScreeningRejection):
        apply_cloud_screening(window, afm, CloudScreeningConfig())


def test_cloud_screening_disabled_is_a_no_op():
    aebd = _make_aebd(n_profiles=21)
    afm = _make_afm(n_profiles=21, cloudy_columns=range(21))
    config = DataConfig(half_width_profiles=5)
    window = extract_window(aebd, reference_lat=50.0, reference_lon=5.0, config=config)

    screened = apply_cloud_screening(window, afm, CloudScreeningConfig(enabled=False))
    assert screened.n_profiles_discarded_by_cloud == 0


def test_fill_gaps_interpolates_partial_profile():
    aebd = _make_aebd(n_profiles=5, n_levels=40)
    config = DataConfig(half_width_profiles=2, min_valid_fraction_for_interp=0.3)
    window = extract_window(aebd, reference_lat=50.0, reference_lon=5.0, config=config)

    window.backscatter[5:10, 1] = np.nan
    window.uncertainty[5:10, 1] = np.nan

    cleaned = fill_gaps_and_prune(window, config)
    assert np.isfinite(cleaned.backscatter[:, 1]).all()


def test_fill_gaps_rejects_case_if_center_profile_fully_invalid():
    aebd = _make_aebd(n_profiles=5, n_levels=40)
    config = DataConfig(half_width_profiles=2)
    window = extract_window(aebd, reference_lat=50.0, reference_lon=5.0, config=config)

    window.backscatter[:, window.center_index] = np.nan
    with pytest.raises(CollocationError):
        fill_gaps_and_prune(window, config)


def test_fill_gaps_remaps_center_index_after_pruning():
    aebd = _make_aebd(n_profiles=5, n_levels=40)
    config = DataConfig(half_width_profiles=2)
    window = extract_window(aebd, reference_lat=50.0, reference_lon=5.0, config=config)

    # Make the profile before the center fully invalid: it must be dropped,
    # and the center column must still point at the real center profile.
    window.backscatter[:, window.center_index - 1] = np.nan
    center_latitude_before = window.latitude[window.center_index]

    cleaned = fill_gaps_and_prune(window, config)
    assert cleaned.backscatter.shape[1] == window.backscatter.shape[1] - 1
    assert cleaned.latitude[cleaned.center_index] == center_latitude_before
