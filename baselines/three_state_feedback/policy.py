"""Three-state feedback heuristic: B5 with budget aborts ("absorbed" attempts) kept apart.

The policy reads only the evidence the shared runner already writes after every
attempt (``attempts.json`` and ``journal.json`` in the run directory). It never
sees test data, makes no model call, and does not change the runner, the backend,
the AIDE search policy or the token accounting. The shared runner calls
``ceiling`` once at the start of each attempt, before any model request.

Rule (frozen in protocols/amendment_three_state_feedback_v1):

* Release rule unchanged from B5 (amendment_feedback_heuristic_v1): fair share
  ``F = (total - previous ceiling) / attempts left``; multiplier 1.5 after an
  improvement, 0.75 after two counted attempts in a row without one, else 1.0;
  the last attempt releases everything; ceilings are cumulative.
* B5 had two outcomes for an attempt that spent tokens: improved or missed. A
  budget abort (runner status ``allowance_exhausted``) was always a miss, even
  when its program had already run and printed a better validation score.
* This rule uses three outcomes:
  - completed attempt: improved or missed, exactly as in B5 (from the journal);
  - absorbed attempt with a result: the program ran without an exception and
    printed a validation score for the task metric. If that score beats the best
    validation score seen so far, the attempt counts as an improvement; if not,
    it is not counted (neither improvement nor miss);
  - absorbed attempt without a usable result: not counted.
  An attempt that spent zero tokens stays a skip, as in B5.
* The printed score is read from the attempt's partial execution output, because
  the review call that would have extracted the metric was cut off. It is used
  only to set the multiplier. It never enters the journal, so it cannot become
  the selected solution (the runner, unchanged, drops aborted nodes).
"""

import json
import math
import re
from fractions import Fraction
from pathlib import Path

from baselines.feedback_heuristic.policy import IMPROVE, NEUTRAL, STALL

BUDGET_ABORT = "allowance_exhausted"
IMPROVING = ("improved", "absorbed_improved")
COUNTED = IMPROVING + ("missed",)
METRIC_WORDS = {"rmse": ("rmse",), "accuracy": ("accuracy", "acc")}
NUMBER = r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"


def partial_metric(attempt, metric):
    """Validation score a budget-aborted attempt printed, or None if there is none to trust."""
    execution = (attempt.get("partial") or {}).get("execution") or {}
    if not execution or execution.get("exc_type"):
        return None
    text = execution.get("term_out") or ""
    text = "".join(text) if isinstance(text, list) else str(text)
    words = "|".join(re.escape(w) for w in METRIC_WORDS.get(metric, (metric,)))
    pattern = re.compile(rf"^\s*validation\b[^\n]*?\b(?:{words})\b[^\n:=]*[:=]\s*{NUMBER}", re.IGNORECASE | re.MULTILINE)
    found = pattern.findall(text)
    if not found:
        return None
    value = float(found[-1])
    if not math.isfinite(value):
        return None
    if metric == "accuracy" and not 0 <= value <= 1:
        return None
    if metric == "rmse" and value < 0:
        return None
    return value


def outcomes(attempts, journal, maximize, metric):
    """Label attempts: improved, missed, absorbed_improved, absorbed or skipped."""
    nodes = iter(journal)
    best = None
    labels = []

    def beats(value):
        return best is None or (value > best if maximize else value < best)

    for attempt in attempts:
        status = attempt.get("status")
        if status == "completed":
            node = next(nodes, None)
            if node is None:
                raise ValueError("completed attempt has no journal node; logs are inconsistent")
            value = node.get("metric")
            valid = not node.get("is_buggy") and isinstance(value, (int, float)) and math.isfinite(value)
            better = valid and beats(value)
            if better:
                best = value
            labels.append("improved" if better else "missed")
        elif status == BUDGET_ABORT:
            if attempt.get("tokens_used", 0) == 0:
                labels.append("skipped")
                continue
            value = partial_metric(attempt, metric)
            if value is not None and beats(value):
                best = value
                labels.append("absorbed_improved")
            else:
                labels.append("absorbed")
        else:
            # agent_stopped / error end the run in the shared runner; keep them visible.
            labels.append("missed")
    return labels


def multiplier(labels):
    counted = [label for label in labels if label in COUNTED]
    if not counted:
        return NEUTRAL, "no evidence yet"
    if counted[-1] in IMPROVING:
        return IMPROVE, "previous counted attempt improved the best validation score"
    if len(counted) >= 2 and counted[-2] not in IMPROVING:
        return STALL, "two consecutive counted attempts without improvement"
    return NEUTRAL, "single counted attempt without improvement"


class ThreeStateFeedback:
    name = "three_state_feedback"
    budget_prompt = False

    def __init__(self, run_dir, maximize, metric):
        self.run_dir = Path(run_dir)
        self.maximize = bool(maximize)
        self.metric = metric
        self.ceilings = []
        self.decisions = []

    def _read(self, name):
        path = self.run_dir / name
        return json.loads(path.read_text()) if path.exists() else []

    def ceiling(self, iteration, total, iterations):
        if iteration != len(self.ceilings):
            raise ValueError("ceilings must be requested once per attempt, in order")
        if not 0 <= iteration < iterations:
            raise ValueError("attempt index out of range")
        previous = self.ceilings[-1] if self.ceilings else 0
        attempts = self._read("attempts.json") if iteration else []
        journal = self._read("journal.json") if iteration else []
        if len(attempts) != iteration:
            raise ValueError("attempt log does not match the current attempt index")
        labels = outcomes(attempts, journal, self.maximize, self.metric)
        factor, reason = multiplier(labels)
        unreleased = total - previous
        fair_share = Fraction(unreleased, iterations - iteration)
        if iteration == iterations - 1:
            release = unreleased
        else:
            release = min(unreleased, math.floor(factor * fair_share))
        current = previous + release
        self.ceilings.append(current)
        self.decisions.append({
            "iteration": iteration,
            "previous_outcomes": labels,
            "absorbed_scores": [partial_metric(a, self.metric) if a.get("status") == BUDGET_ABORT else None
                                for a in attempts],
            "multiplier": str(factor),
            "reason": reason,
            "fair_share": float(fair_share),
            "released": release,
            "cumulative_ceiling": current,
        })
        (self.run_dir / "three_state_decisions.json").write_text(json.dumps(self.decisions, indent=2) + "\n")
        return current
