"""HVG method: Hybrid Variance-Gradient PBLH retrieval from EarthCARE ATLID.

Reference implementation for Rodriguez-Navarro et al., "Improving Planetary
Boundary Layer Height Retrievals from EarthCARE ATLID Observations Using a
Hybrid Variance-Gradient Approach".
"""
from .config import HVGConfig, load_config
from .pipeline import CaseResult, NoCandidateError, process_overpass, run_batch, write_results

__version__ = "0.1.0"

__all__ = [
    "HVGConfig",
    "load_config",
    "CaseResult",
    "NoCandidateError",
    "process_overpass",
    "run_batch",
    "write_results",
    "__version__",
]
