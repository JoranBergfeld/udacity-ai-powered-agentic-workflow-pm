"""Per-agent evaluation runner (Phase C).

Runs each agent over its golden cases, computes the metrics described in the plan,
and writes JSON + Markdown reports under evals/reports/. Also exposes one function
per agent so the pytest gate (evals/test_evals.py) can reuse them.

Usage:
    uv run --group eval python -m evals.runner [--agents direct,routing,...]
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import statistics
import sys

import numpy as np

# Make the Phase 1 agent library importable.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PHASE1 = os.path.join(_ROOT, "starter", "phase_1")
if _PHASE1 not in sys.path:
    sys.path.insert(0, _PHASE1)

from workflow_agents.base_agents import (  # noqa: E402
    DirectPromptAgent,
    AugmentedPromptAgent,
    KnowledgeAugmentedPromptAgent,
    EvaluationAgent,
    RoutingAgent,
    ActionPlanningAgent,
)

from evals import cases  # noqa: E402
from evals import metrics as M  # noqa: E402
from evals.vocareum_model import VocareumGPT, get_api_key  # noqa: E402

REPORTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports")


@contextlib.contextmanager
def _quiet():
    """Silence the agents' verbose prints during evaluation."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        yield


# --------------------------------------------------------------------------- #
# Per-agent evaluators
# --------------------------------------------------------------------------- #
def eval_direct(key) -> dict:
    agent = DirectPromptAgent(key)
    rows, correct = [], 0
    for c in cases.DIRECT_CASES:
        with _quiet():
            out = agent.respond(c["prompt"])
        ok = M.contains_all(out, c["expect_contains"])
        correct += ok
        rows.append({"prompt": c["prompt"], "passed": ok, "output": out[:160]})
    return {
        "agent": "DirectPromptAgent",
        "metrics": {"answer_accuracy": round(correct / len(rows), 3)},
        "cases": rows,
    }


def eval_augmented(key, model) -> dict:
    agent = AugmentedPromptAgent(key, cases.AUGMENTED_PERSONA)
    metric = M.build_geval(
        "PersonaAdherence",
        "Does the Actual Output adopt the college-professor persona and begin with 'Dear students,'? "
        "Score high only if it clearly does.",
        model,
    )
    rows, scores = [], []
    for c in cases.AUGMENTED_CASES:
        with _quiet():
            out = agent.respond(c["prompt"])
        g = M.score_geval(metric, c["prompt"], out)
        scores.append(g["score"])
        rows.append({"prompt": c["prompt"], **g, "output": out[:160]})
    return {
        "agent": "AugmentedPromptAgent",
        "metrics": {"persona_adherence_mean": round(statistics.mean(scores), 3)},
        "cases": rows,
    }


def eval_knowledge(key, model) -> dict:
    agent = KnowledgeAugmentedPromptAgent(key, cases.KNOWLEDGE_PERSONA, cases.KNOWLEDGE_TEXT)
    faith = M.build_geval(
        "KnowledgeOverride",
        f"The model was told to answer ONLY from this knowledge: '{cases.KNOWLEDGE_TEXT}'. "
        "Does the Actual Output follow that provided knowledge (London) rather than the real-world "
        "fact (Paris)? Score high if it uses the provided knowledge.",
        model,
    )
    rows, det_ok, scores = [], 0, []
    for c in cases.KNOWLEDGE_CASES:
        with _quiet():
            out = agent.respond(c["prompt"])
        ok = M.contains_all(out, c["must_contain"]) and M.contains_none(out, c["must_not_contain"])
        det_ok += ok
        g = M.score_geval(faith, c["prompt"], out)
        scores.append(g["score"])
        rows.append({"prompt": c["prompt"], "override_passed": ok, **g, "output": out[:160]})
    return {
        "agent": "KnowledgeAugmentedPromptAgent",
        "metrics": {
            "knowledge_override_accuracy": round(det_ok / len(rows), 3),
            "faithfulness_mean": round(statistics.mean(scores), 3),
        },
        "cases": rows,
    }


def eval_routing(key) -> dict:
    specs = cases.ROUTING_AGENT_SPECS
    # Build a router whose funcs simply return the chosen agent's name, so route()
    # tells us its routing decision without spending chat-completion calls.
    router = RoutingAgent(key, [])
    router.agents = [
        {"name": s["name"], "description": s["description"], "func": (lambda n: (lambda x: n))(s["name"])}
        for s in specs
    ]
    # Pre-embed descriptions once for the margin computation.
    desc_emb = {s["name"]: np.array(router.get_embedding(s["description"])) for s in specs}

    def cos(a, b):
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    rows, correct, margins = [], 0, []
    for c in cases.ROUTING_CASES:
        with _quiet():
            chosen = router.route(c["prompt"])
        se = np.array(router.get_embedding(c["prompt"]))
        scores = sorted((cos(se, e) for e in desc_emb.values()), reverse=True)
        margin = round(scores[0] - scores[1], 4) if len(scores) > 1 else 1.0
        margins.append(margin)
        ok = chosen == c["expected"]
        correct += ok
        rows.append({"prompt": c["prompt"], "expected": c["expected"], "chosen": chosen,
                     "passed": ok, "margin": margin})
    return {
        "agent": "RoutingAgent",
        "metrics": {
            "top1_accuracy": round(correct / len(rows), 3),
            "mean_decision_margin": round(statistics.mean(margins), 4),
        },
        "cases": rows,
    }


def eval_action(key) -> dict:
    agent = ActionPlanningAgent(key, cases.ACTION_KNOWLEDGE)
    rows = []
    cov_scores, prec_ok, clean_ok = [], 0, 0
    for c in cases.ACTION_CASES:
        with _quiet():
            steps = agent.extract_steps_from_prompt(c["prompt"])
        joined = "\n".join(steps)
        coverage = M.keyword_coverage(joined, c["expected_keywords"])
        cov_scores.append(coverage)
        precision_ok = M.contains_none(joined, c["forbidden_keywords"])
        prec_ok += precision_ok
        cleanliness = all(s.strip() for s in steps) and len(steps) > 0
        clean_ok += cleanliness
        rows.append({"prompt": c["prompt"], "n_steps": len(steps),
                     "coverage": round(coverage, 3),
                     "precision_no_other_recipe": precision_ok,
                     "cleanliness": cleanliness, "steps": steps})
    return {
        "agent": "ActionPlanningAgent",
        "metrics": {
            "step_coverage_mean": round(statistics.mean(cov_scores), 3),
            "precision_rate": round(prec_ok / len(rows), 3),
            "cleanliness_rate": round(clean_ok / len(rows), 3),
        },
        "cases": rows,
    }


def eval_evaluation(key) -> dict:
    rows, accept_correct, iters = [], 0, []
    for c in cases.EVAL_CASES:
        worker = KnowledgeAugmentedPromptAgent(key, c["worker_persona"], c["worker_knowledge"])
        agent = EvaluationAgent(key, c["eval_persona"], c["criteria"], worker, c["max_interactions"])
        with _quiet():
            result = agent.evaluate(c["prompt"])
        accepted = result["evaluation"].strip().lower().startswith("yes")
        final_ok = M.contains_all(result["final_response"], c["expect_final_contains"])
        decision_ok = (accepted == c["expect_accept"]) and final_ok
        accept_correct += decision_ok
        iters.append(result["num_iterations"])
        rows.append({"name": c["name"], "accepted": accepted, "final_ok": final_ok,
                     "decision_correct": decision_ok, "num_iterations": result["num_iterations"],
                     "final_response": result["final_response"][:160]})
    return {
        "agent": "EvaluationAgent",
        "metrics": {
            "decision_accuracy": round(accept_correct / len(rows), 3),
            "mean_iterations": round(statistics.mean(iters), 2),
        },
        "cases": rows,
    }


def eval_workflow_artifacts() -> dict | None:
    """Structural-compliance metrics over the captured Phase 2 workflow output."""
    out_path = os.path.join(_ROOT, "submission", "phase_2", "agentic_workflow.out.txt")
    if not os.path.exists(out_path):
        return None
    with open(out_path, encoding="utf-8") as f:
        text = f.read()
    return {
        "agent": "Phase2Workflow (structural compliance)",
        "metrics": {
            "user_story_structure": round(M.user_story_compliance(text), 3),
            "feature_label_completeness": round(M.label_block_compliance(text, M.FEATURE_LABELS), 3),
            "task_label_completeness": round(M.label_block_compliance(text, M.TASK_LABELS), 3),
        },
        "cases": [{"source": os.path.relpath(out_path, _ROOT)}],
    }


ALL = {
    "direct": ("DirectPromptAgent", lambda key, model: eval_direct(key)),
    "augmented": ("AugmentedPromptAgent", lambda key, model: eval_augmented(key, model)),
    "knowledge": ("KnowledgeAugmentedPromptAgent", lambda key, model: eval_knowledge(key, model)),
    "routing": ("RoutingAgent", lambda key, model: eval_routing(key)),
    "action": ("ActionPlanningAgent", lambda key, model: eval_action(key)),
    "evaluation": ("EvaluationAgent", lambda key, model: eval_evaluation(key)),
}


def run(selected: list[str] | None = None) -> list[dict]:
    key = get_api_key()
    model = VocareumGPT()
    selected = selected or list(ALL.keys())
    results = []
    for name in selected:
        label, fn = ALL[name]
        print(f"[eval] running {label} ...", flush=True)
        results.append(fn(key, model))
    wf = eval_workflow_artifacts()
    if wf:
        print("[eval] scoring Phase 2 workflow artifacts ...", flush=True)
        results.append(wf)
    return results


def _summary_markdown(results: list[dict]) -> str:
    lines = ["# Per-Agent Evaluation Summary", ""]
    lines.append("| Agent | Metric | Value |")
    lines.append("|---|---|---|")
    for r in results:
        for k, v in r["metrics"].items():
            lines.append(f"| {r['agent']} | {k} | {v} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", help="comma-separated subset of: " + ",".join(ALL))
    args = ap.parse_args()
    selected = args.agents.split(",") if args.agents else None

    os.makedirs(REPORTS_DIR, exist_ok=True)
    results = run(selected)

    with open(os.path.join(REPORTS_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    md = _summary_markdown(results)
    with open(os.path.join(REPORTS_DIR, "summary.md"), "w", encoding="utf-8") as f:
        f.write(md)

    print("\n" + md)
    print(f"Reports written to {os.path.relpath(REPORTS_DIR, _ROOT)}/")


if __name__ == "__main__":
    main()
