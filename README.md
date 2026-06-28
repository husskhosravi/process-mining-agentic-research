# Process Mining Literature Scout

A small multi-agent research pipeline that takes a process mining topic, searches
academic and industry sources, and produces a structured, practitioner-focused
briefing in Markdown — with the agent critiquing and refining its own draft before
it hands the briefing over.

Built with the [Anthropic SDK](https://github.com/anthropics/anthropic-sdk-python)
while working through Andrew Ng's *Agentic AI* course on [DeepLearning.ai](https://www.deeplearning.ai/). It applies
the three core patterns from that course — **tool use**, **writing**, and
**reflection** — to a real problem I run into in my own work: staying current on a
field that moves quickly.

> Process mining sits at the intersection of academic research (new conformance and
> discovery algorithms) and fast-moving industry tooling. Keeping a useful mental map
> of both is a recurring, manual chore. This automates the first pass.

---

## What it does

Given a topic such as `"conformance checking in process mining"`, the scout:

1. **Researches** it — Claude decides when and how to query arXiv and the web, running
   several focused searches and gathering real source material.
2. **Drafts a briefing** — it synthesises what it found into a structured Markdown
   document (overview, key themes, notable sources, relevance to practice, open
   questions).
3. **Reflects and refines** — a second pass critiques the draft against accuracy,
   completeness, clarity, and practitioner value, then rewrites it to address the
   critique.

The output is a self-contained briefing with a deduplicated references section built
from the sources the agent actually retrieved.

## Architecture

```mermaid
flowchart LR
    T([Topic]) --> R

    subgraph R[1 · Research · tool use]
        direction TB
        L{stop_reason<br/>== tool_use?}
        L -- yes --> X[call search_arxiv<br/>/ search_web] --> L
        L -- no --> F[findings + sources]
    end

    R --> D[2 · Draft briefing<br/>writing]
    D --> C[3a · Critique<br/>reflection]
    C --> V[3b · Revise]
    V --> O([Markdown briefing<br/>+ references])
```

Each stage is one agent, and each agent maps to a pattern from the course:

| Stage | Pattern | What it demonstrates |
|-------|---------|----------------------|
| `research` | Tool use | A real tool-calling loop on `client.messages.create`: the model chooses tools, the app executes them and feeds `tool_result` blocks back until `stop_reason` is no longer `tool_use`. |
| `draft_briefing` | Writing | Turning unstructured findings into a structured, audience-specific document via a focused system prompt. |
| `reflect_and_refine` | Reflection | A genuine critique-then-revise cycle (two calls), not a single pass — the model improves its own output. |

## Project structure

```
process-mining-literature-scout/
├── run.py                  CLI entry point
├── scout/
│   ├── config.py           env loading + tunable settings
│   ├── tools.py            arXiv + web search, with Anthropic tool schemas
│   ├── agents.py           the three agents (research / draft / reflect)
│   └── pipeline.py         orchestration + Markdown assembly
├── examples/
│   └── example_briefing.md illustrative sample output
├── requirements.txt
└── .env.example
```

## Setup

```bash
git clone https://github.com/<your-username>/process-mining-literature-scout.git
cd process-mining-literature-scout

python -m venv .venv && source .venv/bin/activate   # optional but recommended
pip install -r requirements.txt

cp .env.example .env        # then add your ANTHROPIC_API_KEY
```

You need an [Anthropic API key](https://console.anthropic.com). A
[Tavily key](https://tavily.com) is optional — without it the scout still runs using
arXiv alone, and the web search tool reports its own absence to the agent so it adapts.

> **Model note:** the default model is set in `scout/config.py` (and overridable via
> the `SCOUT_MODEL` env var or `--model` flag). Point it at whichever Claude model your
> account has access to.

## Usage

As a CLI:

```bash
python run.py "conformance checking in process mining"
python run.py "predictive process monitoring" --output briefing.md
python run.py "object-centric process mining" --rounds 6 --show-critique
```

As a library:

```python
from scout import run_scout, ScoutConfig

result = run_scout(
    "task mining vs process mining",
    ScoutConfig(max_research_rounds=6),
)

print(result.to_markdown())   # full briefing + references
print(result.critique)        # the editor's reflection step
print(result.sources)         # structured list of retrieved sources
```

## Limitations

- Briefing quality depends on what the search tools surface; niche topics with thin
  arXiv coverage produce thinner briefings.
- There is no automated evaluation harness yet — assessing briefing quality is the
  obvious next step (and the natural place to apply the course's evals material).
- Runs make several model calls, so cost and latency scale with `--rounds`.

## Acknowledgements

The agentic patterns here come from Andrew Ng's *Agentic AI* course on [DeepLearning.ai](https://www.deeplearning.ai/).
The course labs use the OpenAI API and `aisuite`; this project reimplements the same
ideas on the Anthropic SDK and points them at a domain I actually work in.
