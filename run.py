"""Command-line entry point for the Literature Scout.

Examples:
    python run.py "conformance checking in process mining"
    python run.py "object-centric process mining" --output briefing.md
    python run.py "predictive process monitoring" --rounds 6
"""
from __future__ import annotations

import argparse
import sys

from scout.config import ScoutConfig
from scout.pipeline import run_scout


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate a process mining literature briefing using a "
        "research -> draft -> reflect agent pipeline."
    )
    parser.add_argument("topic", help="The process mining topic to research.")
    parser.add_argument(
        "-o", "--output", help="Path to write the briefing Markdown file."
    )
    parser.add_argument("--model", help="Override the Claude model to use.")
    parser.add_argument(
        "--rounds", type=int, help="Max research tool-use rounds (default 8)."
    )
    parser.add_argument(
        "--show-critique",
        action="store_true",
        help="Print the editor's critique as well as the final briefing.",
    )
    args = parser.parse_args()

    config = ScoutConfig()
    if args.model:
        config.model = args.model
    if args.rounds:
        config.max_research_rounds = args.rounds

    try:
        result = run_scout(args.topic, config)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    markdown = result.to_markdown()

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(markdown)
        print(f"\nBriefing written to {args.output}")
    else:
        print("\n" + "=" * 72 + "\n")
        print(markdown)

    if args.show_critique:
        print("\n" + "=" * 72)
        print("\nEDITOR CRITIQUE (reflection step)\n")
        print(result.critique)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
