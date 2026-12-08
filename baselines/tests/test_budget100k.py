"""Offline tests for amendment budget100k_v1 (B5 and B6 at 100,000 tokens). No API key, no cost."""

import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from baselines.budget100k.__main__ import cell_dir, run_cell
from baselines.budget100k.conformance import BUDGET, CONFIG, FROZEN_CONFIG, config_errors, load_config
from baselines.common.data import prepare

ROOT = Path(__file__).resolve().parents[2]
PROMPT, OUTPUT = 1500, 400  # tokens per fake call
ZEBRA_REPLY = ('{"explore": {"a": 0.8, "tokens_basic": 8000, "tokens_great": 30000}, '
               '"refine": {"a": 0.4, "tokens_basic": 5000, "tokens_great": 20000}}')


class FakeAnthropic:
    """Scripted Anthropic Messages client. Every reply starts with a thinking block."""

    def __init__(self, metrics, controller_reply=None):
        self.metrics, self.controller_reply = iter(metrics), controller_reply
        self.requests = []
        self.messages = NS(count_tokens=lambda **r: NS(input_tokens=PROMPT), create=self.create)

    def create(self, **request):
        self.requests.append(request)
        usage = NS(input_tokens=PROMPT, output_tokens=min(OUTPUT, request["max_tokens"]),
                   cache_read_input_tokens=0, cache_creation_input_tokens=0)
        thinking = NS(type="thinking", thinking="(fake reasoning)")
        if self.controller_reply is not None and len(self.requests) == 1:
            return NS(id="ctl", stop_reason="end_turn", usage=usage,
                      content=[thinking, NS(type="text", text=self.controller_reply)])
        if request.get("tools"):
            review = {"is_bug": False, "summary": "ok", "metric": next(self.metrics), "lower_is_better": False}
            return NS(id="r", stop_reason="tool_use", usage=usage,
                      content=[thinking, NS(type="tool_use", name="submit_review", input=review)])
        code = "Solution.\n```python\nprint('accuracy = 0.8')\n```"
        return NS(id="c", stop_reason="end_turn", usage=usage, content=[thinking, NS(type="text", text=code)])


METRICS = [0.7, 0.75, 0.8, 0.8, 0.79, 0.81, 0.82, 0.8, 0.83, 0.84]


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    folder = tmp_path_factory.mktemp("splits") / "prepared"
    prepare(ROOT / "Data", folder)
    return folder


@pytest.fixture
def config():
    cfg = load_config()
    cfg["timeout"] = 20  # test speed only; the paid run uses the amendment config unchanged
    return cfg


def ledger_total(path):
    return sum(json.loads(line)["charged_tokens"] for line in Path(path).read_text().splitlines() if line)


def assert_no_test_split(prepared, out):
    test_rows = (prepared / "credit_g" / "test.csv").read_bytes()
    assert not (out / "workspace/input/test.csv").exists()
    assert not [p for p in out.rglob("*.csv") if p.read_bytes() == test_rows]


def test_config_differs_from_midterm_only_in_budget():
    assert config_errors() == []
    new, frozen = json.loads(CONFIG.read_text()), json.loads(FROZEN_CONFIG.read_text())
    assert new["total_tokens"] == BUDGET == 2 * frozen["total_tokens"]
    assert {k: v for k, v in new.items() if k != "total_tokens"} == {k: v for k, v in frozen.items() if k != "total_tokens"}


def test_b5_feedback_heuristic_at_100k(prepared, tmp_path, config):
    client = FakeAnthropic(METRICS)
    row = run_cell("feedback_heuristic", "credit_g", prepared, tmp_path, client=client, config=config)
    out = cell_dir(tmp_path, "feedback_heuristic", "credit_g")
    result = json.loads((out / "result.json").read_text())
    assert row["within_run_budget"] and result["within_budget"] and result["usage_exact"]
    assert result["total_tokens"] == BUDGET
    assert ledger_total(out / "tokens.jsonl") == result["tokens_used"] == row["total_tokens_charged"]
    assert result["best_validation_metric"] is not None  # a solution was selected
    attempts = json.loads((out / "attempts.json").read_text())
    assert attempts[0]["cumulative_allowance"] == BUDGET // 10  # base release is 10,000
    assert attempts[-1]["cumulative_allowance"] <= BUDGET
    assert json.loads((out / "config.json").read_text())["total_tokens"] == BUDGET
    assert_no_test_split(prepared, out)


@pytest.mark.parametrize("reply,fallback", [(ZEBRA_REPLY, False), ("I cannot decide.", True)])
def test_b6_zebra_at_100k(prepared, tmp_path, config, reply, fallback):
    client = FakeAnthropic(METRICS, controller_reply=reply)
    row = run_cell("zebra", "credit_g", prepared, tmp_path, client=client, config=config)
    out = cell_dir(tmp_path, "zebra", "credit_g")
    summary = json.loads((out.parent / "seed42_zebra" / "zebra_summary.json").read_text())
    controller = PROMPT + OUTPUT
    assert summary["controller"]["fallback"] is fallback  # the parse-failure path uses the predeclared fallback
    assert summary["run_budget"] == BUDGET
    assert summary["agent_budget"] == BUDGET - controller
    assert row["within_run_budget"] and summary["usage_exact"]
    assert ledger_total(out.parent / "seed42_zebra" / "controller_tokens.jsonl") == controller
    assert ledger_total(out / "tokens.jsonl") == summary["agent_tokens"]
    assert summary["total_tokens_charged"] == summary["agent_tokens"] + controller <= BUDGET
    assert summary["best_validation_metric"] is not None
    controller_prompt = json.dumps(client.requests[0]["messages"])
    assert "100000" in controller_prompt and "6500" in controller_prompt  # budget changes, step estimate does not
    assert_no_test_split(prepared, out)


def test_refuses_existing_cell_folder(prepared, tmp_path, config):
    cell_dir(tmp_path, "feedback_heuristic", "kc1").mkdir(parents=True)
    client = FakeAnthropic(METRICS)
    with pytest.raises(SystemExit):
        run_cell("feedback_heuristic", "kc1", prepared, tmp_path, client=client, config=config)
    assert client.requests == []
