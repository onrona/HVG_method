import pytest

from hvg_method.config import ConsensusConfig, HVGConfig, load_config


def test_default_config_loads_from_package():
    config = load_config()
    assert config.monte_carlo.n_simulations == 50
    assert config.detection.min_height_m == 200.0
    assert config.detection.max_height_m == 4500.0


def test_consensus_offsets_match_manuscript_default():
    consensus = ConsensusConfig()
    assert consensus.offsets == (-5, -4, -3, -2, -1, 0, 1, 2, 3, 4)
    assert consensus.tolerance_m == pytest.approx(206.0)


def test_unknown_option_raises():
    with pytest.raises(ValueError):
        HVGConfig.from_dict({"detection": {"not_a_real_option": 1.0}})


def test_roundtrip_through_dict():
    config = HVGConfig()
    config.monte_carlo.n_simulations = 123
    restored = HVGConfig.from_dict(config.to_dict())
    assert restored.monte_carlo.n_simulations == 123
    assert restored.monte_carlo.uncertainty_percentiles == (16.0, 84.0)
