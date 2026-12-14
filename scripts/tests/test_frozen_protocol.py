"""Meaningful negative checks for protocol drift and result admission."""

import json

import pytest

from scripts import freeze_experiment_protocol as frozen


def dump(path, value):
    path.write_text(json.dumps(value))


def test_hash_verifier_detects_modified_and_missing_files(tmp_path):
    original = tmp_path / "data.csv"
    original.write_text("original\n")
    records = {"data.csv": frozen.file_record(original)}
    assert frozen.verify_file_map(tmp_path, records) == []
    original.write_text("modified\n")
    assert "SHA-256 mismatch" in frozen.verify_file_map(tmp_path, records)[0]
    original.unlink()
    assert "Missing file" in frozen.verify_file_map(tmp_path, records)[0]


@pytest.fixture
def cell(tmp_path, monkeypatch):
    config = frozen.read_json(
        frozen.ROOT / "baselines/configs/anthropic_sonnet_50k.json"
    )
    output, run = tmp_path / "protocol", tmp_path / "cell"
    output.mkdir()
    run.mkdir()
    split = tmp_path / "manifest.json"
    split.write_text("{}")
    protocol = {
        "protocol_id": "test",
        "agent": {"config": config, "evaluation_seeds": [42], "upstream_commit": "abc"},
        "tracks": {
            "original_agent_pilot": {
                "datasets": {
                    "credit_g": {
                        "source_sha256": "source",
                        "manifest": "manifest.json",
                        "primary_metric": "accuracy",
                        "maximize": True,
                    }
                }
            }
        },
        "frozen_schedules": {"credit_g": {"weights": [4, 4, 3, 3, 2, 2, 1, 1, 1, 1]}},
    }
    dump(output / "protocol.json", protocol)
    source = "def predict(X):\n    return []\n"
    (run / "best_solution.py").write_text(source)
    dump(run / "journal.json", [{"code": source, "is_buggy": False}])
    event = {
        "charged_tokens": 3000,
        "iteration": 0,
        "cumulative_tokens": 3000,
        "usage_known": True,
    }
    (run / "tokens.jsonl").write_text(json.dumps(event) + "\n")
    result = {
        "task": "credit_g",
        "baseline": "equal_allocation",
        "role": "evaluation",
        "seed": 42,
        "experiment": config,
        "upstream_commit": "abc",
        "status": "budget_exhausted",
        "error": None,
        "usage_exact": True,
        "within_budget": True,
        "total_tokens": 50000,
        "tokens_used": 3000,
        "completed_iterations": 1,
        "attempted_iterations": 2,
        "best_validation_metric": 0.8,
        "source_sha256": "source",
        "split_manifest_sha256": frozen.digest(split),
        "metric": "accuracy",
        "maximize": True,
    }
    path = run / "result.json"
    dump(path, result)
    monkeypatch.setattr(frozen, "ROOT", tmp_path)
    monkeypatch.setattr(frozen, "verify", lambda _: {"conformant": True})
    return output, path, result, event, split


def test_completed_solution_after_budget_stop_is_eligible(cell):
    output, path, *_ = cell
    assert frozen.check_result(output, path)["accounting_and_config_eligible"]


def test_unknown_usage_is_rejected_even_with_a_saved_score(cell):
    output, path, result, event, _ = cell
    result["usage_exact"] = False
    event["usage_known"] = False
    dump(path, result)
    (path.parent / "tokens.jsonl").write_text(json.dumps(event) + "\n")
    outcome = frozen.check_result(output, path)
    assert not outcome["accounting_and_config_eligible"]
    assert any("unknown" in error.lower() for error in outcome["errors"])


def test_uniform_iteration_cannot_borrow_future_allowance(cell):
    output, path, result, event, _ = cell
    result["tokens_used"] = 6000
    event.update(charged_tokens=6000, cumulative_tokens=6000)
    dump(path, result)
    (path.parent / "tokens.jsonl").write_text(json.dumps(event) + "\n")
    outcome = frozen.check_result(output, path)
    assert not outcome["accounting_and_config_eligible"]
    assert "Cumulative usage exceeds policy allowance" in outcome["errors"]


@pytest.mark.parametrize(
    "change", ["config", "split", "seed", "error", "missing_solution"]
)
def test_changed_protocol_inputs_or_failed_cells_are_rejected(cell, change):
    output, path, result, _, split = cell
    if change == "config":
        result["experiment"]["total_tokens"] = 100000
    elif change == "split":
        split.write_text('{"changed":true}')
    elif change == "seed":
        result["seed"] = 43
    elif change == "error":
        result.update(status="error", error="Connection failed")
    else:
        (path.parent / "best_solution.py").unlink()
    dump(path, result)
    assert not frozen.check_result(output, path)["accounting_and_config_eligible"]
