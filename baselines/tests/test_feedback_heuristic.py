import json
from pathlib import Path

import pytest

from baselines.common.data import prepare
from baselines.common.runner import run
from baselines.feedback_heuristic import FeedbackHeuristic
from baselines.feedback_heuristic.policy import (
    IMPROVE,
    NEUTRAL,
    STALL,
    multiplier,
    outcomes,
)

from .fakes import FakeClient
from .test_integration import review

ROOT = Path(__file__).resolve().parents[2]


def write_logs(folder, attempts, journal):
    (folder / "attempts.json").write_text(json.dumps(attempts))
    (folder / "journal.json").write_text(json.dumps(journal))


def done(tokens=300):
    return {"status": "completed", "tokens_used": tokens}


def node(metric, buggy=False):
    return {"metric": metric, "is_buggy": buggy}


def test_outcome_labels_follow_metric_direction():
    attempts = [done(), done(), done(), {"status": "allowance_exhausted", "tokens_used": 0},
                {"status": "allowance_exhausted", "tokens_used": 120}, done()]
    journal = [node(0.5), node(0.4), node(None, buggy=True), node(0.3)]
    assert outcomes(attempts, journal, maximize=False) == [
        "improved", "improved", "missed", "skipped", "missed", "improved"]
    assert outcomes(attempts, journal, maximize=True) == [
        "improved", "missed", "missed", "skipped", "missed", "missed"]


def test_multiplier_rule():
    assert multiplier([]) == (NEUTRAL, "no evidence yet")
    assert multiplier(["missed", "improved"])[0] == IMPROVE
    assert multiplier(["improved", "missed"])[0] == NEUTRAL
    assert multiplier(["missed", "skipped", "missed"])[0] == STALL
    assert multiplier(["missed"])[0] == NEUTRAL


def test_ceilings_are_monotone_capped_and_release_everything(tmp_path):
    policy = FeedbackHeuristic(tmp_path, maximize=True)
    attempts, journal = [], []
    metrics = [0.7, 0.8, 0.8, 0.79, 0.81, None, None, None, 0.9, 0.9]
    ceilings = []
    for i in range(10):
        write_logs(tmp_path, attempts, journal)
        ceilings.append(policy.ceiling(i, 50_000, 10))
        attempts.append(done())
        journal.append(node(metrics[i], buggy=metrics[i] is None))
    assert ceilings == sorted(ceilings)
    assert ceilings[-1] == 50_000
    assert ceilings[0] == 5_000
    assert ceilings[1] - ceilings[0] == 7_500  # improvement -> 1.5 x 45,000/9
    decisions = json.loads((tmp_path / "heuristic_decisions.json").read_text())
    assert [d["multiplier"] for d in decisions[:4]] == ["1", "3/2", "3/2", "1"]
    assert decisions[4]["multiplier"] == "3/4"


def test_ceiling_refuses_out_of_order_calls(tmp_path):
    policy = FeedbackHeuristic(tmp_path, maximize=True)
    with pytest.raises(ValueError):
        policy.ceiling(1, 100, 3)


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    folder = tmp_path_factory.mktemp("splits") / "prepared"
    prepare(ROOT / "Data", folder)
    return folder


def test_real_upstream_agent_with_feedback_heuristic(prepared, tmp_path):
    config = json.loads((ROOT / "baselines/configs/default.json").read_text())
    config.update(total_tokens=4000, iterations=3, timeout=20)
    config["search"]["num_drafts"] = 1
    code = "A simple working solution.\n```python\nprint('accuracy = 0.75')\n```"
    client = FakeClient([code, review(0.75), code, review(0.8), code, review(0.7)])
    out = tmp_path / "run"
    policy = FeedbackHeuristic(out, maximize=True)
    result = run(config, prepared / "credit_g", policy, out, client=client)
    assert result["baseline"] == "feedback_heuristic"
    assert result["status"] == "iteration_limit", result
    assert result["best_validation_metric"] == 0.8
    assert result["within_budget"] and result["tokens_used"] == 900
    attempts = json.loads((out / "attempts.json").read_text())
    # 4000/3 -> 1333; then improvement: 1.5 x 2667/2 -> 2000; last attempt releases all.
    assert [a["cumulative_allowance"] for a in attempts] == [1333, 3333, 4000]
    assert not (out / "workspace/input/test.csv").exists()
