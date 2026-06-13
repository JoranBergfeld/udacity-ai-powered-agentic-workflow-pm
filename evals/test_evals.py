"""Lightweight regression gate (Phase C / SOTA: eval-driven CI).

Runs the cheap, deterministic evaluators live and asserts the agents still meet
their functional thresholds. The full suite (including LLM-judged GEval metrics)
is run via `uv run --group eval python -m evals.runner`.

These tests make real Vocareum API calls; they are skipped automatically when no
API key is configured (e.g. in an offline CI lane).
"""
import os

import pytest

from evals import runner
from evals.vocareum_model import get_api_key

pytestmark = pytest.mark.skipif(
    not os.getenv("OPENAI_API_KEY"),
    reason="No OPENAI_API_KEY configured; skipping live agent evals.",
)


def test_direct_prompt_agent_answers_correctly():
    key = get_api_key()
    result = runner.eval_direct(key)
    assert result["metrics"]["answer_accuracy"] == 1.0


def test_routing_agent_routes_correctly():
    key = get_api_key()
    result = runner.eval_routing(key)
    assert result["metrics"]["top1_accuracy"] == 1.0
    # The router should also be reasonably confident (positive separation).
    assert result["metrics"]["mean_decision_margin"] > 0.02


def test_action_planning_agent_extracts_clean_steps():
    key = get_api_key()
    result = runner.eval_action(key)
    assert result["metrics"]["step_coverage_mean"] >= 0.75
    assert result["metrics"]["cleanliness_rate"] == 1.0
    assert result["metrics"]["precision_rate"] == 1.0


def test_evaluation_agent_makes_correct_decisions():
    key = get_api_key()
    result = runner.eval_evaluation(key)
    assert result["metrics"]["decision_accuracy"] == 1.0
