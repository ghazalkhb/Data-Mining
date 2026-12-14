"""Simple feedback heuristic: a predeclared rule adjusts each attempt's allowance.

The policy reads only the evidence the shared runner already writes after every
attempt (``attempts.json`` and ``journal.json`` in the run directory). It never
sees test data, and it does not change the runner, the backend, the AIDE search
policy or the token accounting. The shared runner calls ``ceiling`` once at the
start of each attempt, before any model request for that attempt.

Rule (frozen in protocols/amendment_feedback_heuristic_v1):

* Unreleased tokens are ``total - previous ceiling``. The fair share for attempt
  ``i`` is the unreleased balance divided by the attempts still to come.
* The previous counted attempt sets a multiplier on that fair share:
  - it produced a new best validation metric        -> ``IMPROVE`` (1.5)
  - it and the counted attempt before it both did not -> ``STALL`` (0.75)
    (a failure, a buggy node or a scored node that did not beat the best)
  - otherwise (first attempt, one isolated miss)      -> ``NEUTRAL`` (1.0)
* An attempt that spent zero tokens because its allowance could not fit the
  prompt is not evidence about the search and is skipped by the rule.
* The last attempt releases everything that remains. Released but unused tokens
  carry forward; future tokens are never borrowed. Ceilings are cumulative.
"""

import json
import math
from fractions import Fraction
from pathlib import Path

IMPROVE = Fraction(3, 2)
NEUTRAL = Fraction(1)
STALL = Fraction(3, 4)


def outcomes(attempts, journal, maximize):
    """Label each attempt 'improved', 'missed' or 'skipped' from runner logs."""
    nodes = iter(journal)
    best = None
    labels = []
    for attempt in attempts:
        if attempt.get("status") != "completed":
            labels.append("skipped" if attempt.get("tokens_used", 0) == 0 else "missed")
            continue
        node = next(nodes, None)
        if node is None:
            raise ValueError("completed attempt has no journal node; logs are inconsistent")
        value = node.get("metric")
        valid = not node.get("is_buggy") and isinstance(value, (int, float)) and math.isfinite(value)
        better = valid and (best is None or (value > best if maximize else value < best))
        if better:
            best = value
        labels.append("improved" if better else "missed")
    return labels


def multiplier(labels):
    counted = [label for label in labels if label != "skipped"]
    if not counted:
        return NEUTRAL, "no evidence yet"
    if counted[-1] == "improved":
        return IMPROVE, "previous attempt improved the best validation metric"
    if len(counted) >= 2 and counted[-2] != "improved":
        return STALL, "two consecutive attempts without improvement"
    return NEUTRAL, "single attempt without improvement"


class FeedbackHeuristic:
    name = "feedback_heuristic"
    budget_prompt = False

    def __init__(self, run_dir, maximize):
        self.run_dir = Path(run_dir)
        self.maximize = bool(maximize)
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
        labels = outcomes(attempts, journal, self.maximize)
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
            "multiplier": str(factor),
            "reason": reason,
            "fair_share": float(fair_share),
            "released": release,
            "cumulative_ceiling": current,
        })
        (self.run_dir / "heuristic_decisions.json").write_text(
            json.dumps(self.decisions, indent=2) + "\n"
        )
        return current
