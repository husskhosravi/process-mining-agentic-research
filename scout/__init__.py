"""Process Mining Literature Scout — a small multi-agent research pipeline.

Public entry points:
    run_scout(topic, config) -> BriefingResult
    ScoutConfig              -> runtime configuration
"""
from .pipeline import run_scout, BriefingResult
from .config import ScoutConfig

__all__ = ["run_scout", "BriefingResult", "ScoutConfig"]
__version__ = "0.1.0"
