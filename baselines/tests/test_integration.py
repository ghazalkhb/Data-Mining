import json
from pathlib import Path
from types import SimpleNamespace as NS

import pandas as pd
import pytest

from baselines.aide_capped import AIDECapped
from baselines.budget_aware import BudgetAware
from baselines.common.data import prepare
from baselines.common.runner import run
from baselines.equal_allocation import EqualAllocation
from baselines.fixed_schedule import FixedSchedule

from .fakes import FakeClient

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    folder = tmp_path_factory.mktemp("splits") / "prepared"
    prepare(ROOT / "Data", folder)
    return folder


def test_all_three_datasets_have_disjoint_complete_splits(prepared):
    for folder in prepared.iterdir():
        manifest = json.loads((folder / "manifest.json").read_text())
        rows = manifest["rows"]
        train, validation, test = (
            set(rows[s]) for s in ("train", "validation", "test")
        )
        assert not train & validation and not train & test and not test & validation
        assert len(train | validation | test) in (1000, 2109, 20640)
        for split in rows:
            frame = pd.read_csv(folder / f"{split}.csv")
            assert len(frame) == len(rows[split])
            assert manifest["target"] in frame


def review(value=0.75):
    return NS(
        status="completed",
        id="review",
        output=[
            NS(
                type="function_call",
                name="submit_review",
                arguments=json.dumps(
                    {
                        "is_bug": False,
                        "summary": "Executed successfully",
                        "metric": value,
                        "lower_is_better": False,
                    }
                ),
            )
        ],
        usage=NS(input_tokens=100, output_tokens=50),
    )


@pytest.mark.parametrize(
    "policy", [AIDECapped(), EqualAllocation(), FixedSchedule([1, 2]), BudgetAware()]
)
def test_real_upstream_agent_execution_and_feedback(prepared, tmp_path, policy):
    config = json.loads((ROOT / "baselines/configs/default.json").read_text())
    config.update(total_tokens=4000, iterations=2, timeout=20)
    config["search"]["num_drafts"] = 1
    code = "A simple working solution.\n```python\nprint('accuracy = 0.75')\n```"
    client = FakeClient([code, review(), code, review(0.8)])
    result = run(config, prepared / "credit_g", policy, tmp_path / "run", client=client)
    assert result["status"] == "iteration_limit", result
    assert result["completed_iterations"] == 2
    assert result["best_validation_metric"] == 0.8
    assert result["tokens_used"] == 600
    assert len(client.requests) == 4
    journal = json.loads((tmp_path / "run/journal.json").read_text())
    assert [node["stage"] for node in journal] == ["draft", "improve"]
    assert "accuracy = 0.75" in journal[0]["execution_output"]
    assert not (tmp_path / "run/workspace/input/test.csv").exists()


def test_budget_stops_between_code_and_feedback(prepared, tmp_path):
    config = json.loads((ROOT / "baselines/configs/default.json").read_text())
    config.update(total_tokens=200, iterations=2, timeout=20)
    client = FakeClient(
        ["Simple solution.\n```python\nprint(0.75)\n```"], output_tokens=100
    )
    result = run(
        config, prepared / "credit_g", AIDECapped(), tmp_path / "run", client=client
    )
    assert result["status"] == "budget_exhausted"
    assert result["completed_iterations"] == 0
    assert result["tokens_used"] == 200
    attempt = json.loads((tmp_path / "run/attempts.json").read_text())[0]
    assert "execution" in attempt["partial"]
    assert not (tmp_path / "run/best_solution.py").exists()


def test_uniform_skips_small_first_allowance_then_rolls_forward(prepared, tmp_path):
    config = json.loads((ROOT / "baselines/configs/default.json").read_text())
    config.update(total_tokens=320, iterations=4, timeout=20)
    code = "Simple solution.\n```python\nprint(0.75)\n```"
    client = FakeClient([code, code], output_tokens=20)
    result = run(
        config,
        prepared / "credit_g",
        EqualAllocation(),
        tmp_path / "run",
        client=client,
    )
    assert result["status"] != "error", result
    assert result["within_budget"]
    attempts = json.loads((tmp_path / "run/attempts.json").read_text())
    assert attempts[0]["tokens_used"] == 0
    assert attempts[0]["status"] == "allowance_exhausted"
    assert attempts[1]["tokens_used"] == 120
    assert len(client.requests) == 2
