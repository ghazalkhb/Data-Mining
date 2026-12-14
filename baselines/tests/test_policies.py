import pytest

from baselines.aide_capped import AIDECapped
from baselines.budget_aware import BudgetAware
from baselines.common.budget import BudgetStop, TokenBudget
from baselines.equal_allocation import EqualAllocation
from baselines.fixed_schedule import FixedSchedule


def test_uniform_rounding_carry_and_no_borrowing():
    budget = TokenBudget(101)
    policy = EqualAllocation()
    assert [policy.ceiling(i, 101, 3) for i in range(3)] == [34, 68, 101]
    budget.activate(0, 34)
    assert budget.reserve(10, 100) == 24
    budget.record({"charged_tokens": 20})
    budget.activate(1, 68)
    assert budget.available == 48  # 14 carried + 34 newly unlocked
    with pytest.raises(BudgetStop):
        budget.reserve(48, 1)


@pytest.mark.parametrize("total", [1, 7, 100, 100003])
@pytest.mark.parametrize("weights", [[1, 1, 1], [4, 2, 1], [1, 2, 4]])
def test_fixed_rounding_and_monotone_ceilings(total, weights):
    policy = FixedSchedule(weights)
    allowances = policy.allowances(total)
    ceilings = [policy.ceiling(i, total, len(weights)) for i in range(len(weights))]
    assert sum(allowances) == total
    assert ceilings == sorted(ceilings)
    assert ceilings[-1] == total


def test_uniform_fixed_is_equal():
    fixed, equal = FixedSchedule([1] * 10), EqualAllocation()
    assert [fixed.ceiling(i, 103, 10) for i in range(10)] == [
        equal.ceiling(i, 103, 10) for i in range(10)
    ]


def test_global_only_policies():
    for policy in (AIDECapped(), BudgetAware()):
        assert policy.ceiling(0, 100, 10) == policy.ceiling(9, 100, 10) == 100
    assert not AIDECapped.budget_prompt
    assert BudgetAware.budget_prompt


def test_invalid_budget_schedule():
    with pytest.raises(ValueError):
        TokenBudget(0)
    for weights in ([], [0, 1], [-1, 2], [float("nan")]):
        with pytest.raises(ValueError):
            FixedSchedule(weights)
    with pytest.raises(ValueError):
        FixedSchedule([1, 2]).ceiling(0, 100, 3)
