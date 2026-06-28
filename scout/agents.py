"""The three agents that make up the Literature Scout pipeline.

Each maps to one of the agentic design patterns from Andrew Ng's
*Agentic AI* course, applied to process-mining literature review:

* :func:`research` -> **tool use**: Claude decides when to call arXiv /
  web search and gathers source material over several rounds.
* :func:`draft_briefing` -> **writing**: Claude synthesises the gathered
  material into a structured briefing.
* :func:`reflect_and_refine` -> **reflection**: Claude critiques its own
  draft, then rewrites it to address the critique.

A small supporting step, :func:`filter_relevant_sources`, prunes the
keyword-match noise that search tools inevitably return so the briefing's
references stay on-topic.

All of these share a single Anthropic client and a :class:`ScoutConfig`.
"""
from __future__ import annotations

import json
import re
from typing import Any

from anthropic import Anthropic

from .config import ScoutConfig
from .tools import TOOL_SCHEMAS, execute_tool, format_tool_result

# --------------------------------------------------------------------------- #
# System prompts
# --------------------------------------------------------------------------- #

RESEARCH_SYSTEM = """You are a research assistant specialising in process mining and \
process intelligence. Your job is to gather high-quality source material on a given \
topic so it can be turned into a briefing for a practitioner audience.

Use the available search tools deliberately:
- Search arXiv for foundational methods, algorithms, and recent academic work.
- Search the web for industry applications, tooling, and practitioner commentary.

Run several focused searches from different angles rather than one broad search. When \
you have gathered enough varied, relevant material, stop calling tools and write a \
concise synthesis of what you found: the main themes, the most relevant sources, and \
any notable gaps or disagreements. Do not invent sources — rely only on what the tools \
return."""

DRAFT_SYSTEM = """You are a process mining domain expert who writes clear, structured \
briefings for a practitioner audience (analysts, consultants, and engineers working \
with process intelligence tools).

Write in Australian English. Produce a briefing in Markdown with these sections:
1. **Overview** — what the topic is and why it matters, in 2-3 sentences.
2. **Key themes** — the main ideas, methods, or debates, as a few short paragraphs.
3. **Notable sources** — the most relevant papers and articles, each with a one-line note on why it matters.
4. **Relevance to practice** — how this connects to real process mining work.
5. **Open questions** — what remains unclear, contested, or worth watching.

Base the briefing strictly on the research findings and sources provided. Do not \
fabricate citations. Keep it tight and skimmable."""

CRITIQUE_SYSTEM = """You are a critical editor reviewing a process mining briefing. \
Assess it honestly against these criteria and respond with specific, actionable feedback:
- Accuracy: are claims supported by the cited sources?
- Completeness: are important themes or caveats missing?
- Clarity and structure: is it skimmable and well organised?
- Practitioner value: would a working process mining professional find it useful?

Be concise. List concrete problems and concrete suggestions. Do not rewrite the briefing."""

REVISE_SYSTEM = """You are a process mining domain expert revising a briefing based on \
editorial feedback. Apply the feedback to produce an improved final version. Keep the \
same Markdown structure, write in Australian English, and do not introduce new citations \
that were not in the original. Return only the revised briefing, with no preamble."""

SOURCE_FILTER_SYSTEM = """You decide which retrieved sources are genuinely relevant to a \
given process mining topic. Search tools return keyword matches that often include \
off-topic results — for example reinforcement-learning "replay", generic "real-time" \
systems, or pure mathematics that merely shares a term with the query.

You will be given a topic and a numbered list of source titles. Return ONLY the numbers of \
the sources that are genuinely about the topic, or directly useful for a briefing on it. \
Respond with a JSON array of integers and nothing else, e.g. [1, 3, 4, 7]. If none are \
relevant, return []."""


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _text(response) -> str:
    """Concatenate the text blocks of a Claude response."""
    return "".join(block.text for block in response.content if block.type == "text").strip()


def _render_sources(sources: list[dict[str, Any]]) -> str:
    """Render retrieved sources as a compact, readable list for the writer."""
    if not sources:
        return "(no sources retrieved)"
    lines = []
    for i, s in enumerate(sources, 1):
        authors = ", ".join(s.get("authors", [])) if s.get("authors") else ""
        meta = f" — {authors}" if authors else ""
        pub = s.get("published")
        pub_str = f" ({pub})" if pub and pub != "n/a" else ""
        lines.append(
            f"[{i}] {s.get('title', '(untitled)')}{meta}{pub_str}\n    {s.get('url', '')}"
        )
    return "\n".join(lines)


def _parse_index_list(text: str, n: int) -> list[int] | None:
    """Parse a JSON array of 1-based indices from model output.

    Returns the in-range, deduplicated indices on success (an empty list
    means "none relevant"), or ``None`` if no array could be parsed — so
    the caller can fall back to keeping everything rather than silently
    dropping all sources.
    """
    match = re.search(r"\[[\d,\s]*\]", text)
    if not match:
        return None
    try:
        values = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    seen: set[int] = set()
    result: list[int] = []
    for v in values:
        if isinstance(v, int) and 1 <= v <= n and v not in seen:
            seen.add(v)
            result.append(v)
    return result


# --------------------------------------------------------------------------- #
# Agent 1 — research (tool use)
# --------------------------------------------------------------------------- #

def research(client: Anthropic, config: ScoutConfig, topic: str) -> dict[str, Any]:
    """Run the tool-using research agent.

    Returns a dict with the agent's synthesised ``findings`` text and the
    list of ``sources`` actually retrieved from the search tools, so the
    briefing can cite real references.
    """
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": f"Research this process mining topic: {topic}"}
    ]
    collected_sources: list[dict[str, Any]] = []

    for _ in range(config.max_research_rounds):
        response = client.messages.create(
            model=config.model,
            max_tokens=config.max_tokens,
            system=RESEARCH_SYSTEM,
            tools=TOOL_SCHEMAS,
            messages=messages,
        )

        if response.stop_reason != "tool_use":
            return {"findings": _text(response), "sources": collected_sources}

        # Record the assistant turn (it carries the tool_use requests).
        messages.append({"role": "assistant", "content": response.content})

        # Execute every tool call in this turn and feed the results back.
        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            result = execute_tool(block.name, block.input)
            for item in result:
                if "error" not in item:
                    collected_sources.append(item)
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": format_tool_result(result),
                }
            )
        messages.append({"role": "user", "content": tool_results})

    # Safety valve: hit the round cap. Ask for a synthesis with what we have.
    messages.append(
        {"role": "user", "content": "Stop searching now and synthesise what you have found."}
    )
    response = client.messages.create(
        model=config.model,
        max_tokens=config.max_tokens,
        system=RESEARCH_SYSTEM,
        messages=messages,
    )
    return {"findings": _text(response), "sources": collected_sources}


# --------------------------------------------------------------------------- #
# Agent 2 — draft briefing (writing)
# --------------------------------------------------------------------------- #

def draft_briefing(
    client: Anthropic, config: ScoutConfig, topic: str, research_result: dict[str, Any]
) -> str:
    """Synthesise research findings into a structured Markdown briefing."""
    user = f"""Topic: {topic}

Research findings:
{research_result['findings']}

Sources retrieved:
{_render_sources(research_result['sources'])}

Write the briefing now."""
    response = client.messages.create(
        model=config.model,
        max_tokens=config.max_tokens,
        system=DRAFT_SYSTEM,
        messages=[{"role": "user", "content": user}],
    )
    return _text(response)


# --------------------------------------------------------------------------- #
# Agent 3 — reflect and refine (reflection)
# --------------------------------------------------------------------------- #

def reflect_and_refine(
    client: Anthropic, config: ScoutConfig, topic: str, draft: str
) -> dict[str, str]:
    """Critique the draft, then rewrite it to address the critique.

    Returns ``{"critique": ..., "briefing": ...}``.
    """
    # Step 1 — critique.
    critique_resp = client.messages.create(
        model=config.model,
        max_tokens=config.max_tokens,
        system=CRITIQUE_SYSTEM,
        messages=[
            {"role": "user", "content": f"Topic: {topic}\n\nBriefing to review:\n\n{draft}"}
        ],
    )
    critique = _text(critique_resp)

    # Step 2 — revise using the critique.
    revise_user = f"""Topic: {topic}

Original briefing:
{draft}

Editorial feedback:
{critique}

Produce the revised briefing."""
    revise_resp = client.messages.create(
        model=config.model,
        max_tokens=config.max_tokens,
        system=REVISE_SYSTEM,
        messages=[{"role": "user", "content": revise_user}],
    )
    return {"critique": critique, "briefing": _text(revise_resp)}


# --------------------------------------------------------------------------- #
# Supporting step — relevance filtering
# --------------------------------------------------------------------------- #

def filter_relevant_sources(
    client: Anthropic, config: ScoutConfig, topic: str, sources: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Keep only the sources genuinely relevant to the topic.

    Search tools match on keywords and return off-topic noise (e.g. an
    RL paper that happens to say "replay"). This asks the model to pick
    the relevant titles by number and returns that subset, preserving
    order. If the response can't be parsed, all sources are kept rather
    than risking an empty references section.
    """
    if not sources:
        return []

    listing = "\n".join(
        f"{i}. {s.get('title', '(untitled)')}" for i, s in enumerate(sources, 1)
    )
    user = (
        f"Topic: {topic}\n\nSources:\n{listing}\n\n"
        "Return the numbers of the relevant sources as a JSON array."
    )
    response = client.messages.create(
        model=config.model,
        max_tokens=config.max_tokens,
        system=SOURCE_FILTER_SYSTEM,
        messages=[{"role": "user", "content": user}],
    )

    keep = _parse_index_list(_text(response), len(sources))
    if keep is None:  # couldn't parse — don't silently drop everything
        return sources
    return [sources[i - 1] for i in keep]
