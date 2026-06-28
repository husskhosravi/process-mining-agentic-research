"""Configuration for the Literature Scout.

Loads environment variables (API keys) from a local ``.env`` file and
centralises tunable settings so the rest of the codebase has no magic
strings. Override any field when constructing :func:`run_scout`.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass
class ScoutConfig:
    """Runtime configuration for a scout run."""

    # Model used for every agent. Change this to whichever Claude model you
    # have access to (e.g. a Haiku model for cheaper/faster runs).
    model: str = os.environ.get("SCOUT_MODEL", "claude-sonnet-4-6")

    # Max tokens per response. Briefings are long, so the writer/editor need room.
    max_tokens: int = 4096

    # Hard cap on research tool-use rounds, to bound cost and runtime.
    max_research_rounds: int = 8

    # Default number of results requested per search call.
    results_per_search: int = 5

    def require_api_key(self) -> None:
        """Fail fast with a clear message if the Anthropic key is missing."""
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. "
                "Copy .env.example to .env and add your key."
            )
