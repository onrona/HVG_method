import datetime as dt

from hvg_method.io_earthcare import (
    parse_orbit_and_frame,
    parse_sensing_start,
    read_aebd,
    read_afm,
    seconds_since_2000_to_datetime,
)


def test_parse_orbit_and_frame():
    name = "ECA_EXAE_ATL_EBD_2A_20250510T010000Z_20250510T024500Z_05385B.h5"
    assert parse_orbit_and_frame(name) == "5385B"


def test_parse_orbit_and_frame_returns_none_for_unrecognized_name():
    assert parse_orbit_and_frame("not_an_earthcare_product.h5") is None


def test_parse_sensing_start():
    name = "ECA_EXAE_ATL_EBD_2A_20250510T010000Z_20250510T024500Z_05385B.h5"
    assert parse_sensing_start(name) == dt.datetime(2025, 5, 10, 1, 0, 0)


def test_seconds_since_2000_to_datetime():
    assert seconds_since_2000_to_datetime(0) == dt.datetime(2000, 1, 1)
    assert seconds_since_2000_to_datetime(86400) == dt.datetime(2000, 1, 2)


def test_read_aebd_roundtrip(synthetic_overpass):
    aebd_path, _afm_path = synthetic_overpass
    aebd = read_aebd(aebd_path)

    assert aebd.orbit_frame == "5385B"
    assert aebd.latitude.shape == aebd.longitude.shape
    assert aebd.backscatter.shape == aebd.height_asl_m.shape
    assert aebd.backscatter.shape == aebd.backscatter_uncertainty.shape
    assert (aebd.backscatter > 0).all()


def test_read_afm_roundtrip(synthetic_overpass):
    _aebd_path, afm_path = synthetic_overpass
    afm = read_afm(afm_path)

    assert afm.featuremask.shape == afm.height_asl_m.shape
    assert afm.elevation_m.shape[0] == afm.featuremask.shape[0]
