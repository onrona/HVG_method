"""Typed configuration for the HVG retrieval, loaded from YAML.

See config/default_config.yaml for the parameter reference (defaults follow
the manuscript, Sect. 3.4, where applicable).
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "default_config.yaml"


@dataclass
class DataConfig:
    half_width_profiles: int = 15
    max_analysis_height_m: float = 6500.0
    collocation_radius_km: float = 20.0
    min_valid_backscatter: float = 0.0
    max_valid_backscatter: float = 3.0e-6
    error_sentinel_threshold_m: float = 1.0
    min_valid_fraction_for_interp: float = 0.3


@dataclass
class CloudScreeningConfig:
    enabled: bool = True
    cloud_height_limit_m: float = 6500.0
    cloud_fraction_threshold_pct: float = 10.0
    max_discarded_fraction_pct: float = 60.0


@dataclass
class DiffusionConfig:
    n_iterations: int = 20
    step_size: float = 0.22
    kappa_percentile: float = 90.0
    edge_stopping_function: str = "rational"


@dataclass
class DiagnosticsConfig:
    variance_window_bins: int = 3


@dataclass
class DetectionConfig:
    min_height_m: float = 200.0
    max_height_m: float = 4500.0
    gradient_confirmation_threshold: float = 0.1


@dataclass
class ConsensusConfig:
    profiles_before: int = 5
    profiles_after: int = 4
    tolerance_bins: int = 2
    vertical_resolution_m: float = 103.0

    @property
    def tolerance_m(self) -> float:
        return self.tolerance_bins * self.vertical_resolution_m

    @property
    def offsets(self) -> tuple[int, ...]:
        return tuple(range(-self.profiles_before, self.profiles_after + 1))


@dataclass
class MonteCarloConfig:
    enabled: bool = True
    n_simulations: int = 50
    random_seed: int = 42
    uncertainty_percentiles: tuple[float, float] = (16.0, 84.0)


@dataclass
class OutputConfig:
    format: str = "csv"
    include_unselected_candidates: bool = True
    # Saves one summary_figure_case_<date>.png per case (quicklook + candidate-layer profile +
    # Monte Carlo summary; see visualization.py) when a figures directory is given. Requires
    # matplotlib (not a core dependency -- install the package's "visualization" extra).
    save_summary_figures: bool = False
    # Half-width (seconds) of along-track context shown in that figure's quicklook panel around
    # the reference point -- wider than the (profile-count-bounded) analysis window itself.
    quicklook_window_seconds: float = 60.0
    # Fixed top of the quicklook panel's height axis (a.g.l.) -- not derived from the data, so a
    # handful of high-altitude noise spikes can't stretch the whole panel.
    quicklook_max_height_m: float = 6000.0


@dataclass
class HVGConfig:
    data: DataConfig = field(default_factory=DataConfig)
    cloud_screening: CloudScreeningConfig = field(default_factory=CloudScreeningConfig)
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    diagnostics: DiagnosticsConfig = field(default_factory=DiagnosticsConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    consensus: ConsensusConfig = field(default_factory=ConsensusConfig)
    monte_carlo: MonteCarloConfig = field(default_factory=MonteCarloConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "HVGConfig":
        path = Path(path) if path is not None else _DEFAULT_CONFIG_PATH
        with open(path, "r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "HVGConfig":
        kwargs: dict[str, Any] = {}
        for name, section_cls in _SECTION_CLASSES.items():
            section_raw = raw.get(name, {}) or {}
            kwargs[name] = _build_section(section_cls, section_raw)
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        return _dataclass_to_dict(self)


_SECTION_CLASSES = {
    "data": DataConfig,
    "cloud_screening": CloudScreeningConfig,
    "diffusion": DiffusionConfig,
    "diagnostics": DiagnosticsConfig,
    "detection": DetectionConfig,
    "consensus": ConsensusConfig,
    "monte_carlo": MonteCarloConfig,
    "output": OutputConfig,
}


def _build_section(section_cls, raw: dict[str, Any]):
    valid_keys = {f.name for f in fields(section_cls)}
    unknown = set(raw) - valid_keys
    if unknown:
        raise ValueError(f"Unknown {section_cls.__name__} option(s): {sorted(unknown)}")
    if "uncertainty_percentiles" in raw:
        raw = dict(raw)
        raw["uncertainty_percentiles"] = tuple(raw["uncertainty_percentiles"])
    return section_cls(**raw)


def _dataclass_to_dict(obj) -> Any:
    if is_dataclass(obj):
        return {f.name: _dataclass_to_dict(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, tuple):
        return list(obj)
    return obj


def load_config(path: str | Path | None = None) -> HVGConfig:
    """Load a configuration, falling back to the packaged defaults."""
    return HVGConfig.from_yaml(path)
