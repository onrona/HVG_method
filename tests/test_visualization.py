import pytest

from hvg_method.pipeline import process_overpass


def test_save_case_summary_figure_creates_png(synthetic_overpass, config, tmp_path):
    pytest.importorskip("matplotlib")
    aebd_path, afm_path = synthetic_overpass
    config.monte_carlo.n_simulations = 5
    config.output.save_summary_figures = True
    figures_dir = tmp_path / "figures"

    process_overpass(
        aebd_path=aebd_path,
        afm_path=afm_path,
        reference_lat=52.3,
        reference_lon=4.8,
        config=config,
        case_id="viz-test",
        figures_dir=figures_dir,
    )

    saved = list(figures_dir.glob("summary_figure_case_*.png"))
    assert len(saved) == 1
    assert saved[0].stat().st_size > 0


def test_process_overpass_warns_without_figures_dir(synthetic_overpass, config, caplog):
    pytest.importorskip("matplotlib")
    aebd_path, afm_path = synthetic_overpass
    config.monte_carlo.n_simulations = 5
    config.output.save_summary_figures = True

    with caplog.at_level("WARNING", logger="hvg_method"):
        process_overpass(
            aebd_path=aebd_path,
            afm_path=afm_path,
            reference_lat=52.3,
            reference_lon=4.8,
            config=config,
            case_id="viz-test-no-dir",
        )

    assert any("save_summary_figures is enabled but no figures_dir" in record.message for record in caplog.records)
