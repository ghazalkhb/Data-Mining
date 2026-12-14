import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from baselines.common.data import prepare
from baselines.feedback_heuristic.__main__ import run_one as run_b5
from baselines.feedback_heuristic.policy import IMPROVE, NEUTRAL, STALL
from baselines.gated_feedback import GatedFeedback
from baselines.gated_feedback.__main__ import CONFIG, check, config_for, run_one
from baselines.gated_feedback.policy import (
    INITIAL_STEP_COST,
    aborts_since_last_completed,
    gate_size,
    multiplier,
    outcomes,
    step_cost_estimate,
)

ROOT = Path(__file__).resolve().parents[2]


class GrowingAnthropic:
    """Scripted Anthropic Messages client with realistic, growing token costs.

    Every reply starts with a thinking block (Sonnet 5.5 can return one), code
    prompts grow with each call (history grows), and an allowance-limited reply
    is cut at max_tokens exactly like the provider would.
    """

    def __init__(self, metrics, code_in=1700, growth=300, code_out=1300, review_in=2100, review_out=300,
                 unparsable=()):
        self.metrics = iter(metrics)
        self.code_in, self.growth, self.code_out = code_in, growth, code_out
        self.review_in, self.review_out = review_in, review_out
        self.unparsable = set(unparsable)
        self.code_calls = 0
        self.requests = []
        self.messages = NS(count_tokens=self.count, create=self.create)

    def _input(self, request):
        return self.review_in if request.get("tools") else self.code_in + self.growth * self.code_calls

    def count(self, **request):
        return NS(input_tokens=self._input(request))

    def create(self, **request):
        self.requests.append(request)
        review = bool(request.get("tools"))
        wanted = self.review_out if review else self.code_out
        out = min(wanted, request["max_tokens"])
        usage = NS(input_tokens=self._input(request), output_tokens=out,
                   cache_read_input_tokens=0, cache_creation_input_tokens=0)
        stop = ("tool_use" if review else "end_turn") if out == wanted else "max_tokens"
        thinking = NS(type="thinking", thinking="private reasoning")
        if review:
            body = {"is_bug": False, "summary": "ok", "metric": next(self.metrics), "lower_is_better": False}
            return NS(id="r", stop_reason=stop, usage=usage,
                      content=[thinking, NS(type="tool_use", name="submit_review", input=body)])
        index = self.code_calls
        self.code_calls += 1
        text = ("I would try a forest." if index in self.unparsable
                else "Plan: simple model.\n```python\nprint('accuracy = 0.8')\n```")
        return NS(id=f"c{index}", stop_reason=stop, usage=usage, content=[thinking, NS(type="text", text=text)])


def done(tokens):
    return {"status": "completed", "tokens_used": tokens}


def abort(tokens):
    return {"status": "allowance_exhausted", "tokens_used": tokens}


def node(metric, buggy=False):
    return {"metric": metric, "is_buggy": buggy}


def write_logs(folder, attempts, journal):
    (folder / "attempts.json").write_text(json.dumps(attempts))
    (folder / "journal.json").write_text(json.dumps(journal))


def test_budget_aborts_are_not_misses():
    attempts = [abort(3587), done(6385), done(6496), abort(4434), abort(4407), abort(0), {"status": "agent_stopped"}]
    journal = [node(0.70), node(0.65)]
    assert outcomes(attempts, journal, maximize=True, metric="accuracy") == [
        "absorbed", "improved", "missed", "absorbed", "absorbed", "skipped", "missed"]
    # B5 v1 would have counted the three budget aborts as misses and stalled.
    assert multiplier(["improved", "absorbed", "absorbed"])[0] == IMPROVE
    assert multiplier(["missed", "absorbed", "missed"])[0] == STALL
    assert multiplier(["absorbed", "absorbed"]) == (NEUTRAL, "no evidence yet")
    assert multiplier(["improved", "missed"])[0] == NEUTRAL


def test_buggy_completed_step_is_a_real_miss():
    assert outcomes([done(6000), done(6000)], [node(0.7), node(None, buggy=True)], True, "accuracy") == ["improved", "missed"]


def test_step_cost_estimate():
    assert step_cost_estimate([])[0] == INITIAL_STEP_COST == 6_500
    assert step_cost_estimate([abort(4000)])[0] == 6_500
    assert step_cost_estimate([done(5159), abort(4000), done(6277), done(7344)])[0] == 7_344  # latest (growth)
    assert step_cost_estimate([done(8000), done(6001)])[0] == 7_001  # mean, rounded up


def test_gate_size_grows_after_budget_aborts():
    assert gate_size(6_500, 0) == 8_450
    assert gate_size(6_500, 1) == 10_985
    assert aborts_since_last_completed([done(6000), abort(4000), abort(0), abort(3000)]) == 2
    assert aborts_since_last_completed([abort(4000), done(6000)]) == 0


def test_gate_tail_and_monotone_ceilings(tmp_path):
    policy = GatedFeedback(tmp_path, maximize=True, metric="accuracy")
    attempts, journal, ceilings = [], [], []
    costs = [5200, 6300, 7300, 7900, 8600, 9100, 9800, 0, 0, 0]
    for i in range(10):
        write_logs(tmp_path, attempts, journal)
        ceilings.append(policy.ceiling(i, 50_000, 10))
        used = sum(a["tokens_used"] for a in attempts)
        cost = min(costs[i], ceilings[-1] - used)
        if cost == costs[i] and cost:
            attempts.append(done(cost))
            journal.append(node(0.7 + 0.01 * i))
        else:
            attempts.append(abort(cost))
    decisions = json.loads((tmp_path / "gated_decisions.json").read_text())
    assert ceilings[0] == 8_450 and decisions[0]["binding"] == "gate"
    assert ceilings == sorted(ceilings) and ceilings[-1] == 50_000
    for d in decisions:
        if d["cumulative_ceiling"] < 50_000:
            assert d["available_this_attempt"] >= d["step_cost_estimate"]
            assert 50_000 - d["cumulative_ceiling"] >= d["step_cost_estimate"]
    assert any(d["binding"].startswith("tail") for d in decisions)


def test_feedback_rule_still_acts_when_budget_is_large(tmp_path):
    policy = GatedFeedback(tmp_path, maximize=True, metric="accuracy")
    write_logs(tmp_path, [], [])
    assert policy.ceiling(0, 100_000, 10) == 10_000
    write_logs(tmp_path, [done(6000)], [node(0.8)])
    assert policy.ceiling(1, 100_000, 10) == 10_000 + 15_000  # 1.5 x 90,000 / 9
    assert json.loads((tmp_path / "gated_decisions.json").read_text())[1]["binding"] == "feedback rule"


def test_ceiling_refuses_out_of_order_or_inconsistent_logs(tmp_path):
    policy = GatedFeedback(tmp_path, maximize=True, metric="accuracy")
    with pytest.raises(ValueError):
        policy.ceiling(1, 50_000, 10)
    write_logs(tmp_path, [], [])
    policy.ceiling(0, 50_000, 10)
    write_logs(tmp_path, [done(9000)], [node(0.7)])
    with pytest.raises(ValueError):
        policy.ceiling(1, 50_000, 10)  # 9,000 used cannot exceed the 6,500 ceiling


def test_100k_config_changes_only_the_total():
    frozen = json.loads(CONFIG.read_text())
    big = config_for(100_000)
    assert big["total_tokens"] == 100_000
    assert {k: v for k, v in big.items() if k != "total_tokens"} == {k: v for k, v in frozen.items() if k != "total_tokens"}
    assert config_for(50_000) == frozen
    with pytest.raises(ValueError):
        config_for(75_000)


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    folder = tmp_path_factory.mktemp("splits") / "prepared"
    prepare(ROOT / "Data", folder)
    return folder


def test_check_passes_on_fresh_splits(prepared):
    assert check(prepared)["status"] == "ok"


def ledger(out):
    return [json.loads(line) for line in (out / "tokens.jsonl").read_text().splitlines() if line.strip()]


def aborted_tokens(out):
    return sum(a["tokens_used"] for a in json.loads((out / "attempts.json").read_text())
               if a["status"] != "completed")


@pytest.mark.parametrize("budget", [50_000, 100_000])
def test_frozen_config_run_through_real_aide(prepared, tmp_path, budget):
    config = config_for(budget)
    config["timeout"] = 20
    metrics = [0.70, 0.72, 0.71, 0.74, 0.74, 0.73, 0.75, 0.75, 0.76, 0.76, 0.77]
    client = GrowingAnthropic(metrics, unparsable={2})
    out = tmp_path / f"b{budget}/evaluation/credit_g/gated_feedback/seed42"
    result = run_one(prepared / "credit_g", out, budget=budget, client=client, config=config)
    assert result["baseline"] == "gated_feedback" and result["error"] is None
    assert result["within_budget"] and result["usage_exact"] and result["total_tokens"] == budget
    assert sum(e["charged_tokens"] for e in ledger(out)) == result["tokens_used"]
    assert result["best_validation_metric"] is not None
    assert (out / "best_solution.py").exists()
    assert not (out / "workspace/input/test.csv").exists()
    assert all("test.csv" not in json.dumps(r) for r in client.requests)
    decisions = json.loads((out / "gated_decisions.json").read_text())
    attempts = json.loads((out / "attempts.json").read_text())
    # Budget aborts can only happen when the gate could not be met: in the tail or last attempt.
    for d, a in zip(decisions, attempts):
        if a["status"] == "allowance_exhausted" and a["tokens_used"] > 0:
            assert d["cumulative_ceiling"] == budget
    saved = json.loads((out / "config.json").read_text())
    assert {k: v for k, v in saved.items() if k not in ("timeout",)} == \
        {k: v for k, v in config_for(budget).items() if k not in ("timeout",)}


def test_gate_wastes_less_than_b5_on_the_same_model(prepared, tmp_path):
    config = json.loads(CONFIG.read_text())
    config["timeout"] = 20
    metrics = [0.70, 0.72, 0.71, 0.74, 0.74, 0.73, 0.75, 0.75, 0.76, 0.76, 0.77]
    b5_out = tmp_path / "b5/evaluation/credit_g/feedback_heuristic/seed42"
    gated_out = tmp_path / "gated/evaluation/credit_g/gated_feedback/seed42"
    b5 = run_b5(prepared / "credit_g", b5_out, client=GrowingAnthropic(metrics), config=dict(config))
    gated = run_one(prepared / "credit_g", gated_out, client=GrowingAnthropic(metrics), config=dict(config))
    assert gated["completed_iterations"] > b5["completed_iterations"]
    assert aborted_tokens(gated_out) < aborted_tokens(b5_out)
