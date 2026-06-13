# AI-Powered Agentic Workflow for Project Management

A reusable library of LLM agents plus a general-purpose technical-project-management workflow, piloted on the
"Email Router" product spec. Beyond the Udacity rubric, this repo adds a per-agent evaluation harness.

## Layout

```
starter/
  phase_1/                         # The agent library + per-agent test scripts (graded)
    workflow_agents/base_agents.py # 7 agents: Direct, Augmented, Knowledge, RAG, Evaluation, Routing, ActionPlanning
    *.py                           # one test script per agent
  phase_2/
    agentic_workflow.py            # The graded PM workflow (Action Planning -> Routing -> role teams)
    agentic_workflow_optimized.py  # ENHANCEMENT: context threading + retry/logging + JSON output
    Product-Spec-Email-Router.txt
    workflow_agents/base_agents.py # synced copy of the library so Phase 2 can import it
evals/                             # ENHANCEMENT: DeepEval per-agent evaluation harness
submission/                        # captured terminal outputs for the test scripts and workflow
reflection.md                      # strengths, limitations, deviations, improvement proposal
```

The graded files (`base_agents.py`, the test scripts, `agentic_workflow.py`) follow the rubric's exact
signatures, prompt wording, and output structures. The enhancements live in separate modules that import the
agents; they never modify graded code. Intentional deviations are documented in `reflection.md`.

## Setup

This project uses [uv](https://docs.astral.sh/uv/) for local development. The Udacity/Vocareum workspace uses
`pip` and `requirements.txt`; both are supported.

```bash
# Local (uv): installs core deps; add --group eval for the evaluation extras
uv sync                      # core + eval + dev (default groups)
uv sync --no-default-groups  # core only (matches requirements.txt)

# Vocareum / pip
pip install -r requirements.txt
```

`requirements.txt` is generated from the core dependency group only
(`uv export --no-default-groups --no-hashes --no-emit-project -o requirements.txt`), so DeepEval and pytest
stay in the `eval` group and the graded environment stays minimal. `uv.lock` pins everything for
reproducibility.

Set your key in `.env` (see `.env.example`): `OPENAI_API_KEY=...` (the Vocareum `voc-...` key). All agents
target the Vocareum endpoint `https://openai.vocareum.com/v1`.

## Run

```bash
# Phase 1: each agent's test script (run from inside phase_1 so the package imports)
cd starter/phase_1 && uv run python direct_prompt_agent.py   # and likewise for each agent

# Phase 2: the graded workflow
cd starter/phase_2 && uv run python agentic_workflow.py

# Phase 2: the enhanced variant (cross-step context, logging, JSON artifact)
cd starter/phase_2 && uv run python agentic_workflow_optimized.py

# Per-agent evaluations (LLM-judged plus deterministic)
uv run --group eval python -m evals.runner          # writes evals/reports/summary.{md,json}
uv run --group eval python -m pytest evals/          # regression gate
```

## Results at a glance

- All seven Phase 1 test scripts pass; outputs in `submission/phase_1/`.
- The Phase 2 workflow produces user stories, product features (4 labels), and engineering tasks (7 labels)
  for the Email Router; output in `submission/phase_2/`.
- Per-agent evaluation summary: `evals/reports/summary.md`.

## License
[License](./LICENSE.md)
