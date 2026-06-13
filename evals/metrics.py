"""Reusable metric helpers.

Two families:
  * deterministic checks (string / structure / classification): cheap, reliable,
    and the basis of the regression gate; and
  * DeepEval GEval metrics (LLM-judged) for semantic qualities like persona
    adherence and knowledge faithfulness.
"""
from __future__ import annotations

import re


# --------------------------------------------------------------------------- #
# Deterministic structural-compliance checks for the Phase 2 artifacts.
# These encode the rubric's required output structures.
# --------------------------------------------------------------------------- #
USER_STORY_RE = re.compile(r"As a .+?,?\s+I want .+?\s+so that .+", re.IGNORECASE | re.DOTALL)
FEATURE_LABELS = ["Feature Name:", "Description:", "Key Functionality:", "User Benefit:"]
TASK_LABELS = [
    "Task ID:", "Task Title:", "Related User Story:", "Description:",
    "Acceptance Criteria:", "Estimated Effort:", "Dependencies:",
]


_LIST_MARKER_RE = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s*")


def _strip_list_marker(line: str) -> str:
    return _LIST_MARKER_RE.sub("", line.strip())


def user_story_compliance(text: str) -> float:
    """Fraction of story-like lines that are well-formed user stories.

    A line is a candidate if, after stripping any leading list marker (e.g. "1." or
    "-"), it begins with "as a". Returns 1.0 when there is at least one candidate and
    (nearly) all match the required structure; 0.0 when there are no candidates.
    """
    candidates = [
        stripped
        for ln in text.splitlines()
        if (stripped := _strip_list_marker(ln)).lower().startswith("as a")
    ]
    if not candidates:
        return 0.0
    matches = sum(1 for ln in candidates if USER_STORY_RE.search(ln))
    return matches / len(candidates)


def label_block_compliance(text: str, labels: list[str]) -> float:
    """Fraction of the required labels that appear in the text.

    1.0 means every required label (e.g. all 7 task fields) is present.
    """
    present = sum(1 for label in labels if label in text)
    return present / len(labels)


def contains_all(text: str, needles: list[str]) -> bool:
    low = text.lower()
    return all(n.lower() in low for n in needles)


def contains_none(text: str, needles: list[str]) -> bool:
    low = text.lower()
    return not any(n.lower() in low for n in needles)


def keyword_coverage(text: str, keywords: list[str]) -> float:
    low = text.lower()
    if not keywords:
        return 1.0
    return sum(1 for k in keywords if k.lower() in low) / len(keywords)


# --------------------------------------------------------------------------- #
# DeepEval GEval metric builders (LLM-judged, Vocareum-backed).
# --------------------------------------------------------------------------- #
def build_geval(name: str, criteria: str, model, threshold: float = 0.5):
    from deepeval.metrics import GEval
    from deepeval.test_case import LLMTestCaseParams

    return GEval(
        name=name,
        criteria=criteria,
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
        model=model,
        threshold=threshold,
    )


def score_geval(metric, input_text: str, actual_output: str) -> dict:
    from deepeval.test_case import LLMTestCase

    tc = LLMTestCase(input=input_text, actual_output=actual_output)
    metric.measure(tc)
    return {
        "score": round(float(metric.score), 3),
        "passed": bool(metric.is_successful()),
        "reason": (metric.reason or "")[:300],
    }
