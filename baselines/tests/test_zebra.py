import json
import math
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from baselines.common.data import prepare
from baselines.zebra import ZebraAllocation
from baselines.zebra.__main__ import CONFIG, run_one
from baselines.zebra.allocation import rate, response, water_fill
from baselines.zebra.controller import STEP_COST_TOKENS, parse, plan

ROOT = Path(__file__).resolve().parents[2]


class FakeAnthropic:
    """Scripted Anthropic Messages client: controller, code and review calls."""

    def __init__(self, controller_reply, metrics, prompt_tokens=1500, output_tokens=400):
        self.controller_reply, self.metrics = controller_reply, iter(metrics)
        self.prompt_tokens, self.output_tokens = prompt_tokens, output_tokens
        self.requests = []
        self.messages = NS(count_tokens=self.count, create=self.create)

    def count(self, **request):
        return NS(input_tokens=self.prompt_tokens)

    def create(self, **request):
        self.requests.append(request)
        usage = NS(input_tokens=self.prompt_tokens, output_tokens=min(self.output_tokens, request["max_tokens"]),
                   cache_read_input_tokens=0, cache_creation_input_tokens=0)
        if len(self.requests) == 1:
            return NS(id="ctl", stop_reason="end_turn", usage=usage,
                      content=[NS(type="text", text=self.controller_reply)])
        if request.get("tools"):
            review = {"is_bug": False, "summary": "ok", "metric": next(self.metrics), "lower_is_better": False}
            return NS(id="r", stop_reason="tool_use", usage=usage,
                      content=[NS(type="tool_use", name="submit_review", input=review)])
        code = "Solution.\n```python\nprint('accuracy = 0.8')\n```"
        return NS(id="c", stop_reason="end_turn", usage=usage, content=[NS(type="text", text=code)])


REPLY = ('Here you go: {"explore": {"a": 0.8, "tokens_basic": 8000, "tokens_great": 30000}, '
         '"refine": {"a": 0.4, "tokens_basic": 5000, "tokens_great": 20000}}')


def test_rate_matches_operating_points():
    b = rate(1000, 5000)
    assert math.isclose(b, math.sqrt(math.log(2) / 1000 * math.log(10) / 5000))
    with pytest.raises(ValueError):
        rate(5000, 1000)


def test_water_fill_sums_to_budget_and_equalises_marginals():
    curves = {"explore": (0.8, rate(8000, 30000)), "refine": (0.4, rate(5000, 20000))}
    split = water_fill(curves, 48_000)
    assert math.isclose(sum(split.values()), 48_000, rel_tol=1e-9)
    # mult_offset optimality: a*b*exp(-b x) / (1 - a exp(-b x)) equal for funded phases
    marginal = [a * b * math.exp(-b * split[p]) / (1 - a * math.exp(-b * split[p])) for p, (a, b) in curves.items()]
    assert math.isclose(marginal[0], marginal[1], rel_tol=1e-4)
    assert response(0.5, 1.0, 10.0) == 0.0  # starved phase gets nothing


def test_parse_and_plan():
    curves = parse(REPLY)
    decided = plan(curves, 48_000, 10)
    assert 1 <= decided["num_drafts"] <= 10
    assert decided["num_drafts"] == max(1, min(10, round(decided["allocation_tokens"]["explore"] / STEP_COST_TOKENS)))
    with pytest.raises(ValueError):
        parse('{"explore": {"a": 2, "tokens_basic": 1, "tokens_great": 2}, "refine": {"a": 1, "tokens_basic": 1, "tokens_great": 2}}')


def test_policy_releases_one_pool():
    policy = ZebraAllocation(47_000)
    assert {policy.ceiling(i, 50_000, 10) for i in range(10)} == {47_000}
    with pytest.raises(ValueError):
        ZebraAllocation(60_000).ceiling(0, 50_000, 10)


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    folder = tmp_path_factory.mktemp("splits") / "prepared"
    prepare(ROOT / "Data", folder)
    return folder


@pytest.mark.parametrize("reply,fallback", [(REPLY, False), ("I cannot decide.", True)])
def test_frozen_config_run_through_real_aide(prepared, tmp_path, reply, fallback):
    config = json.loads(CONFIG.read_text())
    config["timeout"] = 20
    client = FakeAnthropic(reply, [0.7, 0.75, 0.8, 0.8, 0.79, 0.81, 0.82, 0.8, 0.83, 0.84])
    out = tmp_path / "evaluation/credit_g/zebra/seed42"
    summary = run_one(prepared / "credit_g", out, client=client, config=config)
    assert summary["controller"]["fallback"] is fallback
    assert summary["agent_budget"] == 50_000 - 1900
    assert summary["within_run_budget"] and summary["usage_exact"]
    assert summary["total_tokens_charged"] == summary["agent_tokens"] + 1900
    saved = json.loads((out / "config.json").read_text())
    assert saved["search"]["num_drafts"] == summary["num_drafts"]
    assert {k: v for k, v in saved.items() if k != "search"} == {k: v for k, v in config.items() if k != "search"}
    ledger = (out.parent / "seed42_zebra" / "controller_tokens.jsonl").read_text()
    assert json.loads(ledger)["charged_tokens"] == 1900
    stages = [n["stage"] for n in json.loads((out / "journal.json").read_text())]
    assert stages[: summary["num_drafts"]] == ["draft"] * summary["num_drafts"]
    if summary["num_drafts"] < len(stages):
        assert stages[summary["num_drafts"]] != "draft"
