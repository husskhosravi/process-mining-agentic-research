"""Search tools for the Literature Scout research agent.

Each tool is a plain Python function paired with an Anthropic-format
schema (``input_schema``) describing how Claude should call it. Keeping
the implementation and the schema together makes the tool layer easy to
extend: add a function, add a schema, register both in ``TOOL_FUNCTIONS``
and ``TOOL_SCHEMAS``.
"""
from __future__ import annotations

import json
import os
from typing import Any

import arxiv


def search_arxiv(query: str, max_results: int = 5) -> list[dict[str, Any]]:
    """Search arXiv for academic papers matching a query.

    arXiv's API is public and needs no key. Returns a list of dicts with
    title, authors, published date, summary, and links. On failure it
    returns a single ``error`` dict rather than raising, so a transient
    network issue never crashes the agent loop.
    """
    client = arxiv.Client()
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )
    papers: list[dict[str, Any]] = []
    try:
        for result in client.results(search):
            papers.append(
                {
                    "source": "arxiv",
                    "title": result.title.strip(),
                    "authors": [a.name for a in result.authors],
                    "published": (
                        result.published.strftime("%Y-%m-%d")
                        if result.published
                        else "n/a"
                    ),
                    "summary": result.summary.strip().replace("\n", " "),
                    "url": result.entry_id,
                    "pdf_url": result.pdf_url,
                }
            )
    except Exception as exc:  # noqa: BLE001 - degrade gracefully for the agent
        return [{"source": "arxiv", "error": f"arXiv search failed: {exc}"}]
    return papers


def search_web(query: str, max_results: int = 5) -> list[dict[str, Any]]:
    """Search the web via Tavily for industry articles, blogs, and docs.

    Requires ``TAVILY_API_KEY``. If the key is missing the tool degrades
    gracefully and tells the agent so it can rely on arXiv alone.
    """
    api_key = os.environ.get("TAVILY_API_KEY")
    if not api_key:
        return [
            {"source": "web", "error": "TAVILY_API_KEY not set; web search unavailable."}
        ]
    try:
        from tavily import TavilyClient

        client = TavilyClient(api_key=api_key)
        response = client.search(query=query, max_results=max_results)
        results: list[dict[str, Any]] = []
        for item in response.get("results", []):
            results.append(
                {
                    "source": "web",
                    "title": (item.get("title") or "").strip(),
                    "url": item.get("url", ""),
                    "summary": (item.get("content") or "").strip().replace("\n", " "),
                }
            )
        return results
    except Exception as exc:  # noqa: BLE001 - degrade gracefully for the agent
        return [{"source": "web", "error": f"Web search failed: {exc}"}]


TOOL_FUNCTIONS = {
    "search_arxiv": search_arxiv,
    "search_web": search_web,
}

TOOL_SCHEMAS = [
    {
        "name": "search_arxiv",
        "description": (
            "Search arXiv for peer-reviewed and preprint academic papers. Best for "
            "foundational methods, algorithms, and recent research. Use specific "
            "technical terms (e.g. 'conformance checking process mining')."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query using technical keywords.",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Number of papers to return (1-10).",
                    "default": 5,
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "search_web",
        "description": (
            "Search the web for industry articles, vendor documentation, case studies, "
            "and practitioner blog posts. Best for real-world applications, tooling, and "
            "recent commentary that may not appear in academic papers."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query."},
                "max_results": {
                    "type": "integer",
                    "description": "Number of results to return (1-10).",
                    "default": 5,
                },
            },
            "required": ["query"],
        },
    },
]


def execute_tool(name: str, tool_input: dict[str, Any]) -> list[dict[str, Any]]:
    """Dispatch a tool call by name and return its raw structured result."""
    func = TOOL_FUNCTIONS.get(name)
    if func is None:
        return [{"error": f"Unknown tool: {name}"}]
    return func(**tool_input)


def format_tool_result(result: list[dict[str, Any]]) -> str:
    """Serialise structured tool output into text for the model to read."""
    return json.dumps(result, indent=2)
