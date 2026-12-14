import json

import pytest

from baselines.fixed_schedule.select import freeze, load_frozen


def results(tmp_path):
    paths = []
    signature = {
        "total_tokens": 1000,
        "iterations": 2,
        "model": "fake",
        "output_limit": 100,
        "timeout": 10,
        "search": {"num_drafts": 1},
    }
    for task, maximize in (("a", True), ("b", False)):
        for seed in (1, 2):
            for weights, value in (
                ([2, 1], 0.8 if maximize else 0.2),
                ([1, 2], 0.6 if maximize else 0.4),
            ):
                path = tmp_path / f"{task}-{seed}-{weights[0]}.json"
                path.write_text(
                    json.dumps(
                        {
                            "role": "development",
                            "baseline": "fixed_schedule",
                            "status": "iteration_limit",
                            "usage_exact": True,
                            "within_budget": True,
                            "experiment": signature,
                            "weights": weights,
                            "total_tokens": 1000,
                            "source_sha256": task,
                            "split_manifest_sha256": task + "split",
                            "seed": seed,
                            "maximize": maximize,
                            "metric": "accuracy" if maximize else "rmse",
                            "best_validation_metric": value,
                        }
                    )
                )
                paths.append(path)
    return paths, signature


def test_freeze_balanced_ranked_development_and_reject_leakage(tmp_path):
    paths, config = results(tmp_path)
    frozen = tmp_path / "frozen.json"
    artifact = freeze(paths, frozen)
    assert artifact["weights"] == [2, 1]
    task = tmp_path / "task"
    task.mkdir()
    (task / "manifest.json").write_text(json.dumps({"source_sha256": "new"}))
    assert load_frozen(frozen, config, task).weights == [2, 1]
    (task / "manifest.json").write_text(json.dumps({"source_sha256": "a"}))
    with pytest.raises(ValueError, match="used for schedule"):
        load_frozen(frozen, config, task)
    with pytest.raises(FileExistsError):
        freeze(paths, frozen)


def test_unbalanced_selection_rejected(tmp_path):
    paths, _ = results(tmp_path)
    with pytest.raises(ValueError, match="same development"):
        freeze(paths[:-1], tmp_path / "frozen.json")


def test_evaluation_results_rejected(tmp_path):
    paths, _ = results(tmp_path)
    value = json.loads(paths[0].read_text())
    value["role"] = "evaluation"
    paths[0].write_text(json.dumps(value))
    with pytest.raises(ValueError, match="development"):
        freeze(paths, tmp_path / "frozen.json")
