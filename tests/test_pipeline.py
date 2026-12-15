import pandas as pd

from hvg_method.config import HVGConfig
from hvg_method.pipeline import case_result_to_rows, process_overpass, run_batch


def test_process_overpass_recovers_synthetic_pblh(synthetic_overpass, config):
    aebd_path, afm_path = synthetic_overpass
    config.monte_carlo.n_simulations = 10  # keep the test fast

    result = process_overpass(
        aebd_path=aebd_path,
        afm_path=afm_path,
        reference_lat=52.3,
        reference_lon=4.8,
        config=config,
        case_id="test-case",
    )

    assert abs(result.selected_pblh_m - 1800.0) < 250.0
    assert result.monte_carlo.n_valid > 0
    assert result.monte_carlo.lower_percentile_m <= result.monte_carlo.median_m <= result.monte_carlo.upper_percentile_m
    assert len(result.candidates) == len(config.consensus.offsets)
    assert sum(c.is_selected_pblh for c in result.candidates) == 1


def test_candidate_rows_cover_profile_metadata(synthetic_overpass, config):
    aebd_path, afm_path = synthetic_overpass
    config.monte_carlo.n_simulations = 5

    result = process_overpass(aebd_path, 52.3, 4.8, config, afm_path=afm_path)
    rows = case_result_to_rows(result)

    df = pd.DataFrame(rows)
    assert {"profile_latitude", "profile_longitude", "profile_time", "candidate_height_m", "is_selected_pblh"} <= set(df.columns)
    assert df["is_selected_pblh"].sum() == 1
    assert df["case_id"].nunique() == 1


def test_process_overpass_without_afm_still_runs(synthetic_overpass, config):
    aebd_path, _afm_path = synthetic_overpass
    config.monte_carlo.enabled = False

    result = process_overpass(aebd_path, 52.3, 4.8, config)
    assert result.monte_carlo.n_requested == 0


def test_run_batch_reports_rejected_cases_without_raising(synthetic_overpass, config, tmp_path):
    aebd_path, afm_path = synthetic_overpass
    config.monte_carlo.n_simulations = 5

    manifest = pd.DataFrame(
        [
            {"case_id": "good", "aebd_path": str(aebd_path), "afm_path": str(afm_path), "reference_lat": 52.3, "reference_lon": 4.8},
            {"case_id": "too_far", "aebd_path": str(aebd_path), "afm_path": str(afm_path), "reference_lat": 10.0, "reference_lon": 4.8},
        ]
    )
    results = run_batch(manifest, config)

    statuses = dict(zip(results.drop_duplicates("case_id")["case_id"], results.drop_duplicates("case_id")["status"]))
    assert statuses["good"] == "ok"
    assert statuses["too_far"] == "rejected"
