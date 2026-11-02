"""ZEBRA's utility curves and mult_offset water-filling (Hamri & Talgam-Cohen, 2026).

Each phase i has a saturating utility g_i(x) = 1 - a_i * exp(-b_i * x), where
a_i in (0, 1] is the quality ceiling and b_i is the geometric mean of the rates
implied by the controller's two operating points:

    b_basic = ln 2 / tokens_basic      (about 50% of the phase's potential)
    b_great = ln 10 / tokens_great     (about 90% of the phase's potential)
    b_i     = sqrt(b_basic * b_great)

The mult_offset objective maximises prod_i g_i(x_i) subject to sum_i x_i <= B.
Marginal equalisation gives x_i(lam) = max(0, ln(a_i (b_i + lam) / lam) / b_i);
lam is found by bisection so the allocations sum to B. All phases here use the
same model, so tokens are the budget unit (the paper's USD conversion is a
constant factor and cancels).
"""

import math


def rate(tokens_basic, tokens_great):
    if not 0 < tokens_basic < tokens_great:
        raise ValueError("operating points must satisfy 0 < tokens_basic < tokens_great")
    return math.sqrt((math.log(2) / tokens_basic) * (math.log(10) / tokens_great))


def response(a, b, lam):
    return max(0.0, math.log(a * (b + lam) / lam) / b)


def water_fill(curves, budget, tolerance=1e-9, rounds=200):
    """curves: {phase: (a, b)}. Returns {phase: tokens} summing to ``budget``."""
    if budget <= 0:
        raise ValueError("budget must be positive")
    for name, (a, b) in curves.items():
        if not (0 < a <= 1 and b > 0 and math.isfinite(b)):
            raise ValueError(f"invalid curve for {name}: a={a}, b={b}")
    total = lambda lam: sum(response(a, b, lam) for a, b in curves.values())
    low, high = 1e-30, 1.0
    while total(high) > budget:
        high *= 2
    while total(low) < budget:
        low /= 2
        if low < 1e-300:
            break
    for _ in range(rounds):
        mid = math.exp((math.log(low) + math.log(high)) / 2)
        if total(mid) > budget:
            low = mid
        else:
            high = mid
        if high / low - 1 < tolerance:
            break
    raw = {name: response(a, b, high) for name, (a, b) in curves.items()}
    scale = budget / sum(raw.values())
    return {name: value * scale for name, value in raw.items()}
