import math
from fractions import Fraction


class FixedSchedule:
    """Precommitted weights with the same forward-only carry rule as uniform."""

    name = "fixed_schedule"
    budget_prompt = False

    def __init__(self, weights):
        if not weights or any(not math.isfinite(w) or w <= 0 for w in weights):
            raise ValueError("schedule weights must be positive and finite")
        self.weights = list(weights)

    def allowances(self, total):
        # Largest remainder apportionment: deterministic and sums exactly to B.
        weights = [Fraction(str(w)) for w in self.weights]
        quotas = [total * w / sum(weights) for w in weights]
        result = [int(q) for q in quotas]
        order = sorted(range(len(quotas)), key=lambda i: (-(quotas[i] - result[i]), i))
        for i in order[: total - sum(result)]:
            result[i] += 1
        return result

    def ceiling(self, iteration, total, iterations):
        if iterations != len(self.weights):
            raise ValueError("frozen schedule length must match iterations")
        return sum(self.allowances(total)[: iteration + 1])
