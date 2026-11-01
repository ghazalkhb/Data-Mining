import json
from types import SimpleNamespace as NS

import pytest

from baselines.aide_capped import AIDECapped
from baselines.budget_aware import BudgetAware
from baselines.common.backend import CappedBackend
from baselines.common.budget import AgentStop, BudgetStop, TokenBudget
from baselines.common.upstream import load_upstream

from .fakes import FakeClient


@pytest.fixture(autouse=True)
def upstream():
    load_upstream()


def backend(tmp_path, client, total=500, policy=None):
    return CappedBackend(
        client,
        TokenBudget(total),
        policy or AIDECapped(),
        300,
        tmp_path / "tokens.jsonl",
        3,
    )


def test_exact_preflight_and_cap(tmp_path):
    client = FakeClient(["hello"], prompt_tokens=100, output_tokens=100)
    transport = backend(tmp_path, client, total=150)
    assert transport(system_message="hello", model="fake") == "hello"
    assert client.requests[0]["max_output_tokens"] == 50
    assert transport.budget.used == 150
    with pytest.raises(BudgetStop):
        transport(system_message="second", model="fake")
    assert len(client.requests) == 1
    for key, value in client.count_requests[0].items():
        assert client.requests[0][key] == value


def test_invalid_review_still_charged(tmp_path):
    from aide.agent import review_func_spec

    client = FakeClient(
        [
            NS(
                status="completed",
                id="bad",
                output=[],
                usage=NS(input_tokens=100, output_tokens=12),
            )
        ]
    )
    transport = backend(tmp_path, client)
    with pytest.raises(ValueError):
        transport(system_message="review", model="fake", func_spec=review_func_spec)
    assert transport.budget.used == 112
    assert "tools" in client.count_requests[0]


def test_transport_failure_reserves_and_does_not_retry(tmp_path):
    client = FakeClient([TimeoutError("lost reply")])
    transport = backend(tmp_path, client)
    with pytest.raises(RuntimeError, match="conservatively"):
        transport(system_message="hi", model="fake")
    assert transport.budget.used == 400
    assert not transport.budget.events[0]["usage_known"]
    assert len(client.requests) == 1


def test_budget_prompt_only_for_aware_and_stop_charged(tmp_path):
    client = FakeClient(["BUDGET_STOP"])
    transport = backend(tmp_path, client, policy=BudgetAware())
    with pytest.raises(AgentStop):
        transport(system_message="draft", model="fake")
    assert (
        "Remaining before this request: 500"
        in client.requests[0]["input"][0]["content"]
    )
    assert transport.budget.used == 150
    ordinary = backend(tmp_path, FakeClient(["answer"]))
    ordinary(system_message="draft", model="fake")
    assert len(ordinary.client.requests[0]["input"]) == 1


def test_truncated_response_is_charged_and_ends_allowance(tmp_path):
    client = FakeClient(
        [
            NS(
                status="incomplete",
                id="cut",
                usage=NS(input_tokens=100, output_tokens=50),
            )
        ]
    )
    transport = backend(tmp_path, client, total=150)
    with pytest.raises(BudgetStop):
        transport(system_message="hi", model="fake")
    assert transport.budget.used == 150
    assert json.loads((tmp_path / "tokens.jsonl").read_text())["status"] == "incomplete"


def test_preflight_failure_never_generates(tmp_path):
    client = FakeClient(["unused"], prompt_tokens=500)
    transport = backend(tmp_path, client)
    with pytest.raises(BudgetStop):
        transport(system_message="hi", model="fake")
    assert not client.requests


def test_provider_violation_stops_and_logs(tmp_path):
    client = FakeClient(
        [NS(status="completed", id="bad", usage=NS(input_tokens=101, output_tokens=50))]
    )
    transport = backend(tmp_path, client)
    with pytest.raises(RuntimeError, match="violated"):
        transport(system_message="hi", model="fake")
    assert transport.budget.used == 151
    assert (tmp_path / "tokens.jsonl").exists()
