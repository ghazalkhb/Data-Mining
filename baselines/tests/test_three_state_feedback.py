import json
from pathlib import Path

import pytest

from baselines.common.data import prepare
from baselines.feedback_heuristic.__main__ import run_one as run_b5
from baselines.feedback_heuristic.policy import IMPROVE, NEUTRAL, STALL
from baselines.feedback_heuristic.policy import outcomes as b5_outcomes
from baselines.gated_feedback import GatedFeedback
from baselines.tests.test_gated_feedback import GrowingAnthropic
from baselines.three_state_feedback import ThreeStateFeedback
from baselines.three_state_feedback.__main__ import check, config_for, run_one
from baselines.three_state_feedback.policy import multiplier, outcomes, partial_metric

ROOT = Path(__file__).resolve().parents[2]


def done(tokens):
    return {"status": "completed", "tokens_used": tokens}


def absorbed(tokens, out=None, exc=None):
    partial = {} if out is None else {"code": "...", "execution": {"term_out": [out, "\n", "Execution time: 1s"],
                                                                   "exc_type": exc}}
    return {"status": "allowance_exhausted", "tokens_used": tokens, "partial": partial}


def node(metric, buggy=False):
    return {"metric": metric, "is_buggy": buggy}


def test_partial_metric_reads_only_a_clean_printed_validation_score():
    assert partial_metric(absorbed(4000, "Validation accuracy: 0.8000"), "accuracy") == 0.8
    assert partial_metric(absorbed(4000, "Validation RMSE: 0.44320"), "rmse") == 0.4432
    assert partial_metric(absorbed(4000, "Validation accuracy: 0.80\nValidation accuracy: 0.81"), "accuracy") == 0.81
    assert partial_metric(absorbed(4000, "Validation acc = 0.79"), "accuracy") == 0.79
    assert partial_metric(absorbed(4000, "Validation accuracy: 0.80", exc="ValueError"), "accuracy") is None
    assert partial_metric(absorbed(4000, "Validation accuracy: 80.5"), "accuracy") is None  # not on the 0-1 scale
    assert partial_metric(absorbed(4000, "Validation R2: 0.61"), "rmse") is None  # another metric
    assert partial_metric(absorbed(4000, "Training accuracy: 0.99"), "accuracy") is None
    assert partial_metric(absorbed(4000), "accuracy") is None  # code call cut off: no result


def test_three_states_on_the_b5_credit_g_pattern():
    # Shape of the B5 v1 Credit G run: the best printed score (0.800) was in an absorbed attempt.
    attempts = [absorbed(3587, "Validation accuracy: 0.7850"), done(6385), done(6496),
                absorbed(4434, "Validation accuracy: 0.7650"), absorbed(4407, "Validation accuracy: 0.8000"),
                absorbed(3971), absorbed(0)]
    journal = [node(0.775), node(0.745)]
    labels = outcomes(attempts, journal, maximize=True, metric="accuracy")
    assert labels == ["absorbed_improved", "missed", "missed", "absorbed", "absorbed_improved", "absorbed", "skipped"]
    assert b5_outcomes(attempts, journal, True) == ["missed", "improved", "missed", "missed", "missed", "missed", "skipped"]
    assert multiplier(labels[:5])[0] == IMPROVE
    assert multiplier(labels[:6])[0] == IMPROVE  # an absorbed attempt without improvement changes nothing


def test_lower_is_better_and_multiplier():
    attempts = [absorbed(3000, "Validation RMSE: 0.4432"), absorbed(3000, "Validation RMSE: 0.4367"), done(5000)]
    assert outcomes(attempts, [node(0.4421)], maximize=False, metric="rmse") == [
        "absorbed_improved", "absorbed_improved", "missed"]
    assert multiplier(["missed", "absorbed", "missed"])[0] == STALL
    assert multiplier(["absorbed_improved", "missed"])[0] == NEUTRAL
    assert multiplier(["absorbed", "absorbed"]) == (NEUTRAL, "no evidence yet")


def test_release_rule_is_b5_with_three_states(tmp_path):
    policy = ThreeStateFeedback(tmp_path, maximize=True, metric="accuracy")
    (tmp_path / "attempts.json").write_text("[]")
    (tmp_path / "journal.json").write_text("[]")
    assert policy.ceiling(0, 50_000, 10) == 5_000
    (tmp_path / "attempts.json").write_text(json.dumps([absorbed(5000, "Validation accuracy: 0.785")]))
    assert policy.ceiling(1, 50_000, 10) == 5_000 + 7_500  # 1.5 x 45,000 / 9; B5 would give 5,000
    decisions = json.loads((tmp_path / "three_state_decisions.json").read_text())
    assert decisions[1]["previous_outcomes"] == ["absorbed_improved"] and decisions[1]["absorbed_scores"] == [0.785]


def test_gated_allocator_uses_the_same_three_states(tmp_path):
    policy = GatedFeedback(tmp_path, maximize=True, metric="accuracy")
    (tmp_path / "attempts.json").write_text("[]")
    (tmp_path / "journal.json").write_text("[]")
    policy.ceiling(0, 100_000, 10)
    (tmp_path / "attempts.json").write_text(json.dumps([absorbed(9000, "Validation accuracy: 0.785")]))
    policy.ceiling(1, 100_000, 10)
    decisions = json.loads((tmp_path / "gated_decisions.json").read_text())
    assert decisions[1]["previous_outcomes"] == ["absorbed_improved"] and decisions[1]["multiplier"] == str(IMPROVE)


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    folder = tmp_path_factory.mktemp("splits") / "prepared"
    prepare(ROOT / "Data", folder)
    return folder


def test_check_passes_on_fresh_splits(prepared):
    assert check(prepared)["status"] == "ok"


class PrintingAnthropic(GrowingAnthropic):
    """Generated programs print the validation score that the review would report, as real programs do."""

    def __init__(self, metrics, **kwargs):
        super().__init__(metrics, **kwargs)
        self.values = list(metrics)

    def create(self, **request):
        reply = super().create(**request)
        value = self.values[min(self.code_calls - 1, len(self.values) - 1)]
        for block in reply.content:
            if block.type == "text" and "```python" in block.text:
                block.text = f"Plan: simple model.\n```python\nprint('Validation accuracy: {value:.4f}')\n```"
            if block.type == "tool_use":
                block.input = dict(block.input, metric=value)
        return reply


@pytest.mark.parametrize("budget", [50_000, 100_000])
def test_frozen_config_run_through_real_aide(prepared, tmp_path, budget):
    config = config_for(budget)
    config["timeout"] = 20
    metrics = [0.70, 0.72, 0.71, 0.74, 0.74, 0.73, 0.75, 0.75, 0.76, 0.76, 0.77]
    out = tmp_path / f"b{budget}/evaluation/credit_g/three_state_feedback/seed42"
    result = run_one(prepared / "credit_g", out, budget=budget, client=PrintingAnthropic(metrics), config=config)
    assert result["baseline"] == "three_state_feedback" and result["error"] is None
    assert result["within_budget"] and result["usage_exact"] and result["total_tokens"] == budget
    assert result["best_validation_metric"] is not None
    if budget == 50_000:
        b5_out = tmp_path / "b5/evaluation/credit_g/feedback_heuristic/seed42"
        b5_config = dict(config, total_tokens=50_000)
        run_b5(prepared / "credit_g", b5_out, client=PrintingAnthropic(metrics), config=b5_config)
        mine = json.loads((out / "three_state_decisions.json").read_text())
        b5 = json.loads((b5_out / "heuristic_decisions.json").read_text())
        assert any("absorbed_improved" in d["previous_outcomes"] for d in mine)
        assert len(mine) == len(b5) == 10
