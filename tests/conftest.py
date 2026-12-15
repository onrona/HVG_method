import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "examples"))

from synthetic_data import generate_synthetic_overpass  # noqa: E402

from hvg_method.config import HVGConfig  # noqa: E402


@pytest.fixture()
def config() -> HVGConfig:
    return HVGConfig()


@pytest.fixture()
def synthetic_overpass(tmp_path):
    return generate_synthetic_overpass(tmp_path, seed=0)


@pytest.fixture()
def step_profile():
    """A single idealized, noise-free profile with a backscatter decrease at
    1500 m -- deterministic, so unit tests can check the detection mechanism
    itself rather than its (separately tested) noise robustness.
    """
    heights = np.linspace(0.0, 4000.0, 80)
    pblh = 1500.0
    clean = 4.0e-8 + (3.0e-7 - 4.0e-8) / (1.0 + np.exp((heights - pblh) / 50.0))
    return heights, clean, pblh
