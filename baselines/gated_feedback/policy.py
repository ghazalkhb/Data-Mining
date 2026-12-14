"""Gated adaptive allocator: the feedback heuristic (B5) plus three fixes.

The policy reads only the evidence the shared runner already writes after every
attempt (``attempts.json`` and ``journal.json`` in the run directory). It never
sees test data, makes no model call, and does not change the runner, the backend,
the AIDE search policy or the token accounting. The shared runner calls
``ceiling`` once at the start of each attempt, before any model request.

Rule (frozen in protocols/amendment_gated_feedback_v2):

1. Base release (unchanged B5 rule). Unreleased tokens ``U = total - previous
   ceiling``; fair share ``F = U / (attempts left)``. Multiplier 1.5 after a
   new best validation metric, 0.75 after two counted misses in a row, else 1.0.
   Base ceiling = previous ceiling + floor(multiplier x F), capped at total.
2. Three outcomes (the three-state rule of amendment_three_state_feedback_v1,
   imported unchanged). A completed attempt is improved or missed, as in B5. An
   attempt stopped by its allowance (runner status ``allowance_exhausted``) is
   absorbed: if its program ran and printed a validation score that beats the
   best seen so far, it counts as an improvement; otherwise it is not counted.
3. Step-cost estimate. ``C`` = the larger of the mean and the most recent
   token cost of the completed attempts of this run (a completed attempt is one
   full AIDE step: code call + review call). Before any completed attempt,
   ``C = 6,500`` (the value disclosed in amendment_zebra_v1). Because step cost
   grows with history, the gate uses ``E = ceil(C x 1.3^(1 + k))``, where ``k``
   is the number of budget aborts since the last completed attempt (an abort
   shows the estimate was too low, so it is raised again).
4. Gate. The attempt must be able to spend at least ``E`` tokens:
   ceiling = max(base ceiling, tokens used so far + E), capped at total.
   Tail: if the tokens left unreleased after this attempt could not fund
   another estimated step (``total - ceiling < E``), release everything now.
   The last attempt releases everything. Ceilings are cumulative; unused
   released tokens carry forward; future tokens are never borrowed.
"""

import json
import math
from fractions import Fraction
from pathlib import Path

from baselines.three_state_feedback.policy import BUDGET_ABORT, multiplier, outcomes

INITIAL_STEP_COST = 6_500
MARGIN = Fraction(13, 10)


def step_cost_estimate(attempts):
    """Return (C, source, completed step costs): the observed cost of one full step."""
    costs = [a["tokens_used"] for a in attempts if a.get("status") == "completed"]
    if not costs:
        return INITIAL_STEP_COST, "initial value (no completed step yet)", costs
    mean = math.ceil(Fraction(sum(costs), len(costs)))
    estimate = max(mean, costs[-1])
    reason = "latest completed step" if costs[-1] >= mean else "mean of completed steps"
    return estimate, reason, costs


def aborts_since_last_completed(attempts):
    count = 0
    for attempt in reversed(attempts):
        if attempt.get("status") == "completed":
            break
        if attempt.get("status") == BUDGET_ABORT and attempt.get("tokens_used", 0) > 0:
            count += 1
    return count


def gate_size(cost, aborts):
    """Tokens the attempt must be able to spend: C x 1.3^(1 + aborts), rounded up."""
    return math.ceil(cost * MARGIN ** (1 + aborts))


class GatedFeedback:
    name = "gated_feedback"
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
        used = sum(a.get("tokens_used", 0) for a in attempts)
        if used > previous:
            raise ValueError("logged usage exceeds the previous ceiling; logs are inconsistent")

        labels = outcomes(attempts, journal, self.maximize, self.metric)
        factor, reason = multiplier(labels)
        cost, estimate_reason, costs = step_cost_estimate(attempts)
        recent_aborts = aborts_since_last_completed(attempts)
        estimate = gate_size(cost, recent_aborts)
        unreleased = total - previous
        fair_share = Fraction(unreleased, iterations - iteration)

        if iteration == iterations - 1:
            base, current, binding = total, total, "last attempt releases everything"
        else:
            base = previous + min(unreleased, math.floor(factor * fair_share))
            gate = min(total, used + estimate)
            current, binding = (base, "feedback rule") if base >= gate else (gate, "gate")
            if total - current < estimate:
                current, binding = total, "tail: remainder cannot fund another step"
        self.ceilings.append(current)
        self.decisions.append({
            "iteration": iteration,
            "previous_outcomes": labels,
            "multiplier": str(factor),
            "reason": reason,
            "completed_step_costs": costs,
            "step_cost": cost,
            "estimate_source": estimate_reason,
            "budget_aborts_since_last_completed": recent_aborts,
            "step_cost_estimate": estimate,
            "tokens_used_so_far": used,
            "fair_share": float(fair_share),
            "base_ceiling": base,
            "cumulative_ceiling": current,
            "available_this_attempt": current - used,
            "binding": binding,
        })
        (self.run_dir / "gated_decisions.json").write_text(json.dumps(self.decisions, indent=2) + "\n")
        return current
