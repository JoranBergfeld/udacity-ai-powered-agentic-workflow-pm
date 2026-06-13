# Workflow Prompt Variations

The workflow is general-purpose: changing only `workflow_prompt` in `agentic_workflow.py` changes which role
teams the Action Planning Agent + Routing Agent engage, and therefore the shape of the final plan. Two
variations actually run during development:

## Variation A — starter prompt: "What would the development tasks for this product be?"

- The Action Planning Agent returned a **single, paragraph-shaped step** ("breaking down each user story into
  smaller tasks ... SMART ...") rather than a list of discrete steps.
- The Routing Agent sent that one step to the **Development Engineer** only (cosine score ~0.64).
- Result: the workflow produced tasks but **no user stories and no features** — it did not exercise the
  Product or Program Manager teams. This under-delivers against a "full project plan" expectation.

## Variation B — full-plan prompt (the one shipped): "Generate a complete development plan ... 1. user stories 2. features 3. tasks"

- The Action Planning Agent returned **three discrete steps**.
- The Routing Agent dispatched them correctly: step 1 → **Product Manager** (0.591), step 2 → **Program
  Manager** (0.666), step 3 → **Development Engineer** (0.708).
- Each role's evaluation loop accepted on the first interaction, and the consolidated plan contained all three
  artifact types with the required structures (stories `As a … I want … so that …`; features with
  Feature Name / Description / Key Functionality / User Benefit; tasks with the seven task fields).

## How the workflow adapts

The adaptation is entirely data-driven: the Action Planning Agent's decomposition determines how many steps
exist and what each asks for, and the Routing Agent independently matches each step to the role whose
description is most semantically similar. No control flow is hard-coded to the three roles — a prompt asking
only for a "risk assessment" or "only the key features" would route only to whichever role(s) match, which is
the point of an agentic (vs. scripted) workflow.

To reproduce: edit `workflow_prompt` in `agentic_workflow.py` and re-run
`uv run python agentic_workflow.py`.
